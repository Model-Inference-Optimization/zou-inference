#!/usr/bin/env python3
"""Build task3's 128-history SWE-bench C128 corpus.

The source records and prompt construction intentionally match the existing
SWE-bench independent-prefix corpus used for the Huang Zhiyang comparison. The
output stores token IDs, so scored requests bypass any client-side re-templating
and the 124K/4K boundary is exact.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any


HEAD = (
    "You are working in a large repository. The task is stated below, followed by a long "
    "sequence of repository evidence (real GitHub issues and their patches). The final "
    "excerpt may end mid-document.\n\nTASK:\n"
)
TAIL = (
    "\n\nBased on the evidence below, describe the minimal code change that fixes the issue, "
    "with the exact file paths and function names involved.\n\nREPOSITORY EVIDENCE:\n"
)
TARGET_TOKENS = 131072
PREFIX_TOKENS = 126976
NEW_TOKENS = 4096


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def token_hash(tokens: list[int]) -> str:
    digest = hashlib.sha256()
    for token in tokens:
        digest.update(int(token).to_bytes(4, "little", signed=False))
    return digest.hexdigest()


def load_encoder(model_root: Path):
    candidates = [
        model_root.parent.parent / ".venv/lib/python3.12/site-packages/vllm/tokenizers/deepseek_v4_encoding.py",
        Path("/home/zoujiarui/aiinfra/.venv/lib/python3.12/site-packages/vllm/tokenizers/deepseek_v4_encoding.py"),
    ]
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("task3_deepseek_v4_encoding", path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module, path
    raise FileNotFoundError("DeepSeek V4 prompt encoder was not found")


def render_prompt(encoder: Any, text: str) -> str:
    return encoder.encode_messages(
        [{"role": "user", "content": text}],
        thinking_mode="thinking",
        drop_thinking=True,
        reasoning_effort="high",
    )


def count_tokens(tokenizer: Any, encoder: Any, text: str) -> int:
    rendered = render_prompt(encoder, text)
    return len(tokenizer.encode(rendered, add_special_tokens=False).ids)


def fit_reference(tokenizer: Any, encoder: Any, header: str, reference: str) -> tuple[str, int]:
    """Truncate only real evidence text until the rendered prompt is exact."""
    full = header + reference
    rendered = render_prompt(encoder, full)
    encoded = tokenizer.encode(rendered, add_special_tokens=False)
    start = rendered.index(full)
    end = start + len(full)
    suffix_tokens = sum(offset_start >= end for offset_start, _ in encoded.offsets)
    estimate = max(
        0,
        encoded.offsets[max(0, TARGET_TOKENS - suffix_tokens)][0] - start - len(header),
    )
    best: tuple[int, int, str] | None = None
    for radius in (24, 96, 384):
        lo, hi = max(0, estimate - radius), min(len(reference), estimate + radius)
        while lo <= hi:
            cut = (lo + hi) // 2
            prompt = header + reference[:cut]
            count = count_tokens(tokenizer, encoder, prompt)
            if best is None or abs(count - TARGET_TOKENS) < abs(best[0] - TARGET_TOKENS):
                best = (count, cut, prompt)
            if count == TARGET_TOKENS:
                return prompt, cut
            if count < TARGET_TOKENS:
                lo = cut + 1
            else:
                hi = cut - 1
        if best is not None:
            for cut in range(max(0, best[1] - 16), min(len(reference), best[1] + 16) + 1):
                prompt = header + reference[:cut]
                count = count_tokens(tokenizer, encoder, prompt)
                if count == TARGET_TOKENS:
                    return prompt, cut
                if abs(count - TARGET_TOKENS) < abs(best[0] - TARGET_TOKENS):
                    best = (count, cut, prompt)
    raise RuntimeError(f"could not fit exact {TARGET_TOKENS} tokens; nearest={best[0] if best else None}")


def load_instances(path: Path) -> list[dict[str, str]]:
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        problem = (row.get("problem_statement") or "").strip()
        if len(problem) < 80:
            continue
        rows.append(
            {
                "id": str(row.get("instance_id")),
                "repo": str(row.get("repo")),
                "problem": problem,
                "patch": (row.get("patch") or "").strip(),
            }
        )
    if len(rows) < 128:
        raise RuntimeError(f"source contains only {len(rows)} usable SWE-bench records")
    return rows


def build(args: argparse.Namespace) -> None:
    source_bytes = args.source.read_bytes()
    instances = load_instances(args.source)
    tokenizer_path = args.model / "tokenizer.json"
    tokenizer_bytes = tokenizer_path.read_bytes()
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    encoder, encoder_path = load_encoder(args.model)
    pieces = [
        f"\n\n--- {item['repo']} ({item['id']}) ---\n{item['problem']}\n{item['patch']}"
        for item in instances
    ]
    records: list[dict[str, Any]] = []
    for variant in range(args.histories):
        anchor = instances[(variant * 137 + 11) % len(instances)]
        header = HEAD + anchor["problem"] + "\n\nTASK-ID: " + anchor["id"] + TAIL
        start = (variant * 173) % len(pieces)
        reference = "".join(pieces[(start + offset) % len(pieces)] for offset in range(len(pieces)))
        prompt, cut = fit_reference(tokenizer, encoder, header, reference)
        rendered = render_prompt(encoder, prompt)
        ids = list(tokenizer.encode(rendered, add_special_tokens=False).ids)
        if len(ids) != TARGET_TOKENS:
            raise RuntimeError(f"history {variant} has {len(ids)} tokens")
        records.append(
            {
                "history_id": variant,
                "anchor_instance_id": anchor["id"],
                "anchor_repo": anchor["repo"],
                "prompt_token_ids": ids,
                "prompt_tokens": len(ids),
                "prefix_tokens": PREFIX_TOKENS,
                "new_tokens": NEW_TOKENS,
                "prompt_token_sha256": token_hash(ids),
                "reference_prefix_chars": cut,
            }
        )
        if (variant + 1) % 8 == 0:
            print(f"prepared {variant + 1}/{args.histories}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    with args.output.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
    output_bytes = args.output.read_bytes()
    first_blocks = {token_hash(r["prompt_token_ids"][:256]) for r in records}
    if len(first_blocks) != args.histories:
        raise RuntimeError("first 256-token blocks are not unique")
    manifest = {
        "schema_version": 1,
        "profile": "swebench-huang-c128-v1",
        "source_dataset": "SWE-bench modified prompts: real issue + real patch evidence",
        "source_path": str(args.source),
        "source_sha256": sha256_bytes(source_bytes),
        "source_records": len(instances),
        "histories": args.histories,
        "prompt_tokens": TARGET_TOKENS,
        "reused_prefix_tokens": PREFIX_TOKENS,
        "new_input_tokens": NEW_TOKENS,
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": sha256_bytes(tokenizer_bytes),
        "encoder_path": str(encoder_path),
        "encoder_sha256": sha256_bytes(encoder_path.read_bytes()),
        "generation": {
            "anchor_index": "(history_id * 137 + 11) % source_records",
            "evidence_start": "(history_id * 173) % source_records",
            "template": "task1-agent /tmp/prepare_multi.py compatible",
            "filler": False,
        },
        "output_path": str(args.output),
        "output_sha256": sha256_bytes(output_bytes),
        "unique_first_block_count": len(first_blocks),
        "records": [
            {
                "history_id": r["history_id"],
                "anchor_instance_id": r["anchor_instance_id"],
                "anchor_repo": r["anchor_repo"],
                "prompt_token_sha256": r["prompt_token_sha256"],
                "first_block_sha256": token_hash(r["prompt_token_ids"][:256]),
            }
            for r in records
        ],
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "manifest": str(manifest_path), "histories": len(records)}))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("/tmp/swebench_all.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--histories", type=int, default=128)
    args = parser.parse_args()
    if args.histories != 128:
        raise SystemExit("task3 C128 requires exactly 128 histories")
    build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
