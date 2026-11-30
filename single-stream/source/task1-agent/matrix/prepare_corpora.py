#!/usr/bin/env python3
"""Prepare CPU-only, source-traceable synthetic tasks from local public libraries.

No HTTP, model loading, GPU access, downloads, or writes under models/.  Source
documents are concatenated once per request and the final excerpt is truncated;
there is no random-token generation or repeated filler.  These are synthetic
technical workloads, not a representative production conversation distribution.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import random
import sys
import sysconfig
from pathlib import Path

VERSION = "1.0"
LENGTHS = (256, 2048, 8192, 32768, 131072)
ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent / "models/DeepSeek-V4-Flash-0731"
OUTPUT = ROOT / "outputs/bench/workloads/sota-matrix-v1"
_ENCODER = None


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def encoder_path():
    candidates = [Path(sysconfig.get_paths()["purelib"])]
    candidates += [ROOT.parent / ".venv/lib/python3.12/site-packages"]
    for base in candidates:
        path = base / "vllm/tokenizers/deepseek_v4_encoding.py"
        if path.is_file():
            return path
    raise FileNotFoundError("Installed DeepSeek V4 prompt encoder is required")


def local_encoder():
    global _ENCODER
    if _ENCODER is None:
        path = encoder_path()
        spec = importlib.util.spec_from_file_location("matrix_dsv4_encoding_cpu", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _ENCODER = module
    return _ENCODER


def load_local_tokenizer(path=MODEL):
    """Use the Rust tokenizer directly; neither transformers nor torch is imported."""
    from tokenizers import Tokenizer
    path = Path(path)
    return Tokenizer.from_file(str(path / "tokenizer.json" if path.is_dir() else path))


def render_messages(messages, kwargs=None):
    """Match installed vLLM deepseek_v4.py defaults for text-only messages."""
    kwargs = dict(kwargs or {})
    supported = {"thinking", "enable_thinking", "drop_thinking", "reasoning_effort"}
    extra = set(kwargs) - supported
    if extra:
        raise ValueError("Unverified DeepSeek template options: " + ", ".join(sorted(extra)))
    thinking = bool(kwargs.get("thinking")) or bool(kwargs.get("enable_thinking"))
    if "thinking" not in kwargs and "enable_thinking" not in kwargs:
        thinking = True
    mode = "thinking" if thinking else "chat"
    effort = kwargs.get("reasoning_effort")
    if not isinstance(effort, str):
        effort = "high" if thinking else None
    elif effort == "none":
        mode, effort = "chat", None
    elif effort == "max":
        pass
    elif effort in ("low", "minimal", "medium"):
        effort = "low"
    else:
        effort = "high"
    return local_encoder().encode_messages(
        messages, thinking_mode=mode, drop_thinking=kwargs.get("drop_thinking", True),
        reasoning_effort=effort,
    )


def count_messages(tokenizer, messages, kwargs=None):
    return len(tokenizer.encode(render_messages(messages, kwargs), add_special_tokens=False).ids)


def template_identity(model=MODEL):
    model = Path(model)
    encoder = encoder_path()
    wrapper = encoder.with_name("deepseek_v4.py")
    return {
        "mode": "deepseek_v4", "thinking": True, "reasoning_effort": "high",
        "tokenizer_path": str(model),
        "tokenizer_sha256": sha256((model / "tokenizer.json").read_bytes()),
        "encoder_path": str(encoder), "encoder_sha256": sha256(encoder.read_bytes()),
        "wrapper_sha256": sha256(wrapper.read_bytes()),
    }


def anchor_prompt(path=ROOT / "scripts/perf.py"):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CODE_PROMPT"
                                               for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Original CODE_PROMPT was not found")


TASKS = {
    "code": [
        "Implement a typed Python LRU cache with TTL and locking. Use the references to justify design choices, and include pytest tests for expiry and concurrent updates.",
        "Implement a typed bounded priority work queue with cancellation and stable ordering. Use the references below, document invariants, and include pytest edge-case tests.",
        "Implement a typed streaming statistics accumulator with merge support. Use the references below, discuss numerical accuracy, and include pytest tests.",
        "Implement a typed record-processing pipeline with validation, grouping, and deterministic output. Use the references below and include pytest tests for malformed records.",
    ],
    "math": [
        "Explain and derive an exact method for solving linear systems over rational numbers. Use the reference excerpts, give worked examples, and verify each result.",
        "Explain polynomial factorization and root multiplicity using the reference excerpts. Give exact worked examples and discuss assumptions and counterexamples.",
        "Derive symbolic differentiation and integration rules illustrated by the reference excerpts. Give worked examples and verify results independently.",
        "Develop a tutorial on finite sums, recurrences, and generating functions using the references. Include proofs, worked examples, and explicit boundary conditions.",
    ],
    "chat": [
        "A student is learning scientific Python. Explain the reference material in a friendly tutorial with concrete examples, common mistakes, and a practical study plan.",
        "A colleague is reviewing a numerical data-processing design. Summarize the reference material, compare tradeoffs, and answer likely follow-up questions in plain language.",
        "Help a new developer understand the reference material. Connect its concepts, explain when each technique is useful, and propose a gradual learning exercise.",
        "Write an accessible technical discussion of the reference material for an engineering team. Give examples, distinguish assumptions from guarantees, and suggest review questions.",
    ],
}


def source_documents(kind):
    """Return public-library texts only, never arbitrary project/user content."""
    purelib = ROOT.parent / ".venv/lib/python3.12/site-packages"
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    if not (stdlib / "functools.py").is_file():
        stdlib = Path("/usr/lib/python3.12")
    if kind == "math":
        roots = [("sympy", purelib / "sympy")]
    else:
        roots = [("numpy", purelib / "numpy")]
        if kind == "chat":
            roots.append(("sympy", purelib / "sympy"))
    paths = []
    for label, root in roots:
        paths.extend((label, root, p) for p in sorted(root.rglob("*.py"))
                     if not any(x in {"tests", "testing", "benchmarks", "__pycache__"} for x in p.parts))
    if kind != "math":
        for name in ("functools.py", "heapq.py", "bisect.py", "dataclasses.py", "typing.py",
                     "decimal.py", "fractions.py", "statistics.py", "csv.py", "textwrap.py",
                     "difflib.py", "copy.py", "collections/__init__.py", "json/encoder.py",
                     "json/decoder.py", "_pydecimal.py"):
            p = stdlib / name
            if p.is_file():
                paths.append(("python-stdlib", stdlib, p))
    documents, seen = [], set()
    for label, root, path in paths:
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        label_path = label + "/" + str(path.relative_to(root))
        if kind == "chat":
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            blocks = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    doc = ast.get_docstring(node, clean=False)
                    if doc and len(doc) >= 120:
                        blocks.append((doc, getattr(node, "lineno", 1), getattr(node, "name", "module")))
        else:
            blocks = [(text, 1, "file")]
        for text, line, symbol in blocks:
            content_hash = sha256(text)
            if len(text) < 120 or content_hash in seen:
                continue
            seen.add(content_hash)
            documents.append({"text": text, "path": str(path), "label": label_path,
                              "source_sha256": sha256(raw), "text_sha256": content_hash,
                              "start_line": line, "symbol": symbol,
                              "extraction": "literal_docstring" if kind == "chat" else "source_file"})
    return documents


def build_reference(documents, kind, variant, minimum_chars=1000000):
    order = list(documents)
    random.Random(20261103 + variant * 173 + list(TASKS).index(kind) * 1009).shuffle(order)
    pieces, spans, pos = [], [], 0
    for doc in order:
        heading = f"\n\n--- {doc['label']}:{doc['start_line']} ({doc['symbol']}) ---\n"
        piece = heading + doc["text"]
        pieces.append(piece)
        spans.append({k: v for k, v in doc.items() if k != "text"} |
                     {"heading_start": pos, "text_start": pos + len(heading),
                      "text_end": pos + len(piece), "source_text_chars": len(doc["text"])})
        pos += len(piece)
        if pos >= minimum_chars:
            break
    return "".join(pieces), spans


def fit_reference(tokenizer, header, reference, target, tolerance=0):
    """Truncate real reference text at a character boundary; never insert filler."""
    full = header + reference
    render = render_messages([{"role": "user", "content": full}])
    encoded = tokenizer.encode(render, add_special_tokens=False)
    start = render.index(full)
    end = start + len(full)
    suffix_tokens = sum(a >= end for a, b in encoded.offsets)
    if len(encoded.ids) < target:
        raise ValueError(f"Source pool only yields {len(encoded.ids)} tokens, need {target}")
    estimate = max(0, encoded.offsets[max(0, target - suffix_tokens)][0] - start - len(header))
    best = None
    # Usually exact after one or two prefix-boundary adjustments. BPE may merge
    # the final token differently, so verify the complete rendered request.
    for radius in (24, 96, 384):
        lo, hi = max(0, estimate - radius), min(len(reference), estimate + radius)
        while lo <= hi:
            cut = (lo + hi) // 2
            prompt = header + reference[:cut]
            count = count_messages(tokenizer, [{"role": "user", "content": prompt}])
            if best is None or abs(count - target) < abs(best[0] - target):
                best = (count, cut, prompt)
            if count == target:
                return prompt, cut, count
            if count < target:
                lo = cut + 1
            else:
                hi = cut - 1
        # Local exhaustive check handles nonmonotonic BPE boundaries.
        for cut in range(max(0, best[1] - 12), min(len(reference), best[1] + 12) + 1):
            prompt = header + reference[:cut]
            count = count_messages(tokenizer, [{"role": "user", "content": prompt}])
            if count == target:
                return prompt, cut, count
            if abs(count - target) < abs(best[0] - target):
                best = (count, cut, prompt)
    if best is not None and abs(best[0] - target) <= tolerance:
        return best[2], best[1], best[0]
    raise ValueError(f"Unable to fit {target} tokens without filler; nearest={best[0]}")


def clipped_sources(spans, cut):
    sources = []
    for span in spans:
        if span["heading_start"] >= cut:
            break
        used = max(0, min(cut, span["text_end"]) - span["text_start"])
        if used == 0:
            continue
        source = {k: v for k, v in span.items() if k not in {"heading_start", "text_start", "text_end"}}
        source.update(included_chars=used, truncated=used < span["source_text_chars"])
        sources.append(source)
    return sources


def write_new(path, content):
    data = content.encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Refusing to overwrite different corpus: " + str(path))
        return
    with path.open("xb") as f:
        f.write(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    parser.add_argument("--tolerance", type=int, default=0)
    args = parser.parse_args(argv)
    if not 0 <= args.tolerance <= 8:
        parser.error("tolerance must be within 0..8")
    tokenizer = load_local_tokenizer(args.model)
    manifest = {"version": VERSION, "corpus_kind": "synthetic_tasks_grounded_in_local_public_library_text",
                "distribution_warning": "Not representative of real production requests; chat is technical explanation.",
                "filler_policy": "Distinct real documents/docstrings per request; final excerpt truncation only; no random tokens or repeated filler.",
                "template": template_identity(args.model), "tolerance_tokens": args.tolerance,
                "records_per_condition": 4, "corpora": {}}
    prompt = anchor_prompt()
    anchor = {"messages": [{"role": "user", "content": prompt}]}
    anchor_tokens = count_messages(tokenizer, anchor["messages"])
    if anchor_tokens != 169:
        raise ValueError(f"Legacy anchor template mismatch: expected169 got{anchor_tokens}")
    write_new(args.out / "anchor.jsonl", json.dumps(anchor, ensure_ascii=False) + "\n")
    manifest["anchor"] = {"path": str(args.out / "anchor.jsonl"), "prompt_tokens": anchor_tokens,
                          "prompt_sha256": sha256(prompt), "source": "scripts/perf.py:CODE_PROMPT",
                          "role": "user", "text_unchanged": True}
    pools = {kind: source_documents(kind) for kind in TASKS}
    references = {(kind, variant): build_reference(pools[kind], kind, variant)
                  for kind in TASKS for variant in range(4)}
    for target in args.lengths:
        for kind, tasks in TASKS.items():
            records, details = [], []
            for variant, task in enumerate(tasks):
                header = task + "\n\nReference excerpts follow. The final excerpt may end mid-document.\n"
                reference, spans = references[(kind, variant)]
                prompt, cut, count = fit_reference(tokenizer, header, reference, target, args.tolerance)
                records.append({"messages": [{"role": "user", "content": prompt}]})
                details.append({"variant": variant, "task": task, "requested_tokens": target,
                                "actual_tokens": count, "delta_tokens": count - target,
                                "prompt_chars": len(prompt), "prompt_sha256": sha256(prompt),
                                "reference_prefix_chars": cut, "sources": clipped_sources(spans, cut)})
            path = args.out / kind / f"isl{target}.jsonl"
            data = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
            write_new(path, data)
            manifest["corpora"][f"{kind}:{target}"] = {"path": str(path), "sha256": sha256(data),
                                                       "records": details,
                                                       "total_input_tokens": sum(d["actual_tokens"] for d in details)}
            print(f"{kind}:{target} ready tokens={[d['actual_tokens'] for d in details]} bytes={len(data.encode())}", flush=True)
    manifest["torch_imported"] = "torch" in sys.modules
    if manifest["torch_imported"]:
        raise RuntimeError("Unexpected torch import in CPU corpus preparation")
    write_new(args.out / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print("manifest", args.out / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
