#!/usr/bin/env python3
"""Run the fixed task3 C128 replenish benchmark against /v1/completions."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from workload import (
    PROFILE,
    WorkloadShape,
    build_manifest,
    formal_prompt,
    branch_tokens,
    load_corpus,
    prefix_tokens,
    WARMUP_BRANCH_TOKENS,
    token_hash,
    warmup_prompt,
)


@dataclass
class RequestRecord:
    phase: str
    history_id: int
    request_ordinal: int
    dp_rank: int
    prompt_sha256: str
    expected_prompt_tokens: int
    started_offset_s: float
    first_token_offset_s: float | None
    finished_offset_s: float
    http_status: int | None
    completion_tokens: int | None
    prompt_tokens: int | None
    cached_tokens: int | None
    response_text_sha256: str | None
    response_characters: int
    usage: dict[str, Any] | None
    error: str | None

    @property
    def ttft_s(self) -> float | None:
        if self.first_token_offset_s is None:
            return None
        return self.first_token_offset_s - self.started_offset_s

    @property
    def e2e_s(self) -> float:
        return self.finished_offset_s - self.started_offset_s

    @property
    def decode_tps(self) -> float | None:
        if self.first_token_offset_s is None or not self.completion_tokens:
            return None
        decode_s = self.finished_offset_s - self.first_token_offset_s
        if decode_s <= 0 or self.completion_tokens <= 1:
            return None
        return (self.completion_tokens - 1) / decode_s


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(fraction * len(ordered))))
    return ordered[index]


def cached_tokens_from_usage(usage: dict[str, Any] | None) -> int | None:
    if not usage:
        return None
    details = usage.get("prompt_tokens_details") or {}
    value = details.get("cached_tokens")
    if value is None:
        value = usage.get("cached_tokens")
    return int(value) if value is not None else None


def make_payload(
    model: str,
    prompt: list[int],
    output_tokens: int,
    seed: int,
) -> bytes:
    body: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "temperature": 0,
        "seed": seed,
        "min_tokens": output_tokens,
        "max_tokens": output_tokens,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    return json.dumps(body, separators=(",", ":")).encode()


def make_headers(
    api_key: str | None, dp_rank: int, rank_header: str | None
) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if rank_header:
        headers[rank_header] = str(dp_rank)
    return headers


def perform_request(
    *,
    url: str,
    api_key: str | None,
    payload: bytes,
    phase: str,
    history_id: int,
    request_ordinal: int,
    dp_rank: int,
    prompt_sha256: str,
    expected_prompt_tokens: int,
    epoch: float,
    timeout_s: float,
    rank_header: str | None,
) -> RequestRecord:
    started = time.perf_counter()
    first_token: float | None = None
    usage: dict[str, Any] | None = None
    status: int | None = None
    pieces: list[str] = []
    error: str | None = None
    headers = make_headers(api_key, dp_rank, rank_header)
    request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            status = response.status
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if event.get("usage"):
                    usage = event["usage"]
                choices = event.get("choices") or []
                if first_token is None and any(
                    "text" in choice and choice.get("finish_reason") is None
                    for choice in choices
                ):
                    first_token = time.perf_counter()
                for choice in choices:
                    text = choice.get("text") or ""
                    if text:
                        pieces.append(text)
    except urllib.error.HTTPError as exc:
        status = exc.code
        error = exc.read().decode("utf-8", errors="replace")[:2000]
    except Exception as exc:  # raw evidence records the concrete client failure
        error = f"{type(exc).__name__}: {exc}"
    finished = time.perf_counter()
    text = "".join(pieces)
    completion_tokens = usage.get("completion_tokens") if usage else None
    prompt_tokens = usage.get("prompt_tokens") if usage else None
    return RequestRecord(
        phase=phase,
        history_id=history_id,
        request_ordinal=request_ordinal,
        dp_rank=dp_rank,
        prompt_sha256=prompt_sha256,
        expected_prompt_tokens=expected_prompt_tokens,
        started_offset_s=started - epoch,
        first_token_offset_s=None if first_token is None else first_token - epoch,
        finished_offset_s=finished - epoch,
        http_status=status,
        completion_tokens=completion_tokens,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens_from_usage(usage),
        response_text_sha256=token_hash(text.encode()) if text else None,
        response_characters=len(text),
        usage=usage,
        error=error,
    )


def prepare_requests(
    shape: WorkloadShape,
    model: str,
    dp_size: int,
    corpus: list[dict] | None = None,
) -> tuple[list[tuple[bytes, str]], dict[tuple[int, int], tuple[bytes, str]]]:
    warmups: list[tuple[bytes, str]] = []
    formal: dict[tuple[int, int], tuple[bytes, str]] = {}
    for history_id in range(shape.histories):
        rank = history_id % dp_size
        prompt = warmup_prompt(shape, history_id, corpus)
        warmups.append(
            (
                make_payload(model, prompt, 1, shape.seed),
                token_hash(prompt),
            )
        )
        for ordinal in (0, 1):
            prompt = formal_prompt(shape, history_id, ordinal, corpus)
            formal[(history_id, ordinal)] = (
                make_payload(
                    model,
                    prompt,
                    shape.output_tokens,
                    shape.seed,
                ),
                token_hash(prompt),
            )
    return warmups, formal


def summarize(
    records: list[RequestRecord],
    shape: WorkloadShape,
    formal_wall_s: float,
) -> dict[str, Any]:
    successful = [
        record
        for record in records
        if record.http_status == 200
        and record.error is None
        and record.prompt_tokens == shape.prefix_tokens + shape.new_tokens
        and record.completion_tokens == shape.output_tokens
    ]
    completion_total = sum(record.completion_tokens or 0 for record in successful)
    ttft = [record.ttft_s for record in successful if record.ttft_s is not None]
    e2e = [record.e2e_s for record in successful]
    decode = [record.decode_tps for record in successful if record.decode_tps is not None]
    cache_evidence = [record.cached_tokens for record in successful]
    cache_complete = all(value == shape.prefix_tokens for value in cache_evidence)
    return {
        "planned_requests": shape.formal_requests,
        "recorded_requests": len(records),
        "successful_requests": len(successful),
        "formal_wall_seconds": formal_wall_s,
        "successful_completion_tokens": completion_total,
        "aggregate_output_tokens_per_second": (
            completion_total / formal_wall_s if formal_wall_s > 0 else None
        ),
        "ttft_seconds": {
            "p50": percentile(ttft, 0.50),
            "p95": percentile(ttft, 0.95),
        },
        "e2e_seconds": {
            "p50": percentile(e2e, 0.50),
            "p95": percentile(e2e, 0.95),
        },
        "decode_tokens_per_second": {
            "formula": "(completion_tokens - 1) / (finished - first_completion_event)",
            "p5": percentile(decode, 0.05),
            "p50": percentile(decode, 0.50),
            "p95": percentile(decode, 0.95),
        },
        "cache_evidence": {
            "source": "response_usage.prompt_tokens_details.cached_tokens",
            "records_with_evidence": sum(value is not None for value in cache_evidence),
            "all_equal_expected_prefix": cache_complete,
        },
        "valid_primary_result": (
            len(records) == shape.formal_requests
            and len(successful) == shape.formal_requests
            and cache_complete
        ),
    }


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--contract", type=Path, default=root / "configs/workload-contract.json")
    parser.add_argument("--url", default="http://127.0.0.1:8001/v1/completions")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--dp-size", type=int, required=True)
    parser.add_argument("--rank-header", default="X-data-parallel-rank")
    parser.add_argument("--no-rank-header", action="store_true")
    parser.add_argument("--warmup-workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--results-root", type=Path, default=root / "results")
    parser.add_argument("--api-key-env", default="TASK3_API_KEY")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--diagnostic", action="store_true",
                        help="Preserve a diagnostic run without admitting it to the primary scoreboard.")
    parser.add_argument("--branch-offset", type=int, default=0,
                        help="Select prompt suffixes; fixed comparisons must use identical offset and fresh service cache.")
    parser.add_argument("--reload-gate", action="store_true",
                        help="Require exact old-prefix cache hits before formal C128; record supplying tier.")
    parser.add_argument("--reuse-warmup-from", type=Path,
                        help="Reuse successful history preparation from an earlier run on the same live service.")
    parser.add_argument("--reference-manifest", type=Path,
                        help="Require all history and formal prompt hashes to match this manifest.")
    parser.add_argument("--decode-warmup-tokens", type=int, default=0,
                        help="Compile decode/spec shapes at C128 on disjoint suffixes before formal timing.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    shape = WorkloadShape.from_contract(args.contract)
    shape = replace(shape, branch_offset=args.branch_offset)
    corpus = load_corpus(shape)
    if shape.formal_requests != shape.histories * 2:
        raise SystemExit("contract requires exactly two formal requests per history")
    if shape.max_inflight != shape.histories:
        raise SystemExit("replenish scheduler requires max_inflight == histories")
    rank_header = None if args.no_rank_header else args.rank_header
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = args.results_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    source_dir = run_dir / "measurement-source"
    source_dir.mkdir()
    source_hashes = {}
    for source in (Path(__file__), Path(__file__).with_name("workload.py"), args.contract):
        data = source.read_bytes()
        (source_dir / source.name).write_bytes(data)
        source_hashes[source.name] = hashlib.sha256(data).hexdigest()
    manifest = build_manifest(shape, args.dp_size, corpus)
    write_json(run_dir / "workload-manifest.json", manifest)
    if args.reference_manifest:
        reference = json.loads(args.reference_manifest.read_text())
        keys = ("history_id", "prefix_sha256", "formal_prompt_sha256", "formal_prompt_tokens")
        actual = [{k: h[k] for k in keys} for h in manifest["histories"]]
        expected = [{k: h[k] for k in keys} for h in reference["histories"]]
        if actual != expected:
            raise SystemExit("formal prompts do not match the fixed reference manifest")
    run_config = {
        "run_id": run_id,
        "status": "preparing",
        "purpose": "diagnostic" if args.diagnostic else "score",
        "measurement_source_sha256": source_hashes,
        "profile": shape.profile,
        "comparison_scope": "task3_engineering_only",
        "url": args.url,
        "model": args.model,
        "dp_size": args.dp_size,
        "rank_header": rank_header,
        "contract": str(args.contract),
        "branch_offset": args.branch_offset,
        "reference_manifest": str(args.reference_manifest) if args.reference_manifest else None,
        "decode_warmup_tokens": args.decode_warmup_tokens,
        "warmup_reference": str(args.reuse_warmup_from) if args.reuse_warmup_from else None,
        "service_run": str((args.results_root / "service-runs/current").resolve()),
        "api_key_source": args.api_key_env if os.environ.get(args.api_key_env) else None,
        "corpus_path": str(shape.corpus_path) if shape.corpus_path else None,
        "corpus_sha256": (
            hashlib.sha256(shape.corpus_path.read_bytes()).hexdigest()
            if shape.corpus_path and shape.corpus_path.is_file()
            else None
        ),
    }
    write_json(run_dir / "run-config.json", run_config)
    print(f"Preparing request bodies in {run_dir}", flush=True)
    warmups, formal_payloads = prepare_requests(shape, args.model, args.dp_size, corpus)
    run_config["prepared_formal_requests"] = len(formal_payloads)
    run_config["status"] = "prepared"
    write_json(run_dir / "run-config.json", run_config)
    if args.prepare_only:
        print(json.dumps({"run_dir": str(run_dir), "status": "prepared"}))
        return 0

    api_key = os.environ.get(args.api_key_env)
    warmup_epoch = time.perf_counter()
    warmup_records: list[RequestRecord] = []
    warmup_reference = []
    if args.reuse_warmup_from:
        source = json.loads((args.reuse_warmup_from / "warmup-records.json").read_text())
        source_config = json.loads((args.reuse_warmup_from / "run-config.json").read_text())
        if source_config["dp_size"] != args.dp_size or source_config["url"] != args.url:
            raise SystemExit("warmup reference uses a different DP layout or endpoint")
        if source_config.get("service_run") and source_config["service_run"] != run_config["service_run"]:
            raise SystemExit("warmup reference uses a different service run")
        if len(source) != shape.histories or not all(
            r["http_status"] == 200 and r["error"] is None
            and r["prompt_tokens"] == shape.prefix_tokens + WARMUP_BRANCH_TOKENS
            for r in source
        ):
            raise SystemExit("warmup reference is incomplete or uses the wrong replay boundary")
        warmup_reference = [RequestRecord(**r) for r in source]
        print(json.dumps({"phase": "warmup_reused", "histories": len(source),
                          "source": str(args.reuse_warmup_from)}), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.warmup_workers) as pool:
        futures = []
        for history_id, (payload, prompt_sha) in enumerate([] if warmup_reference else warmups):
            futures.append(
                pool.submit(
                    perform_request,
                    url=args.url,
                    api_key=api_key,
                    payload=payload,
                    phase="warmup",
                    history_id=history_id,
                    request_ordinal=-1,
                    dp_rank=history_id % args.dp_size,
                    prompt_sha256=prompt_sha,
                    expected_prompt_tokens=shape.prefix_tokens + WARMUP_BRANCH_TOKENS,
                    epoch=warmup_epoch,
                    timeout_s=args.timeout,
                    rank_header=rank_header,
                )
            )
        for future in concurrent.futures.as_completed(futures):
            warmup_records.append(future.result())
            if len(warmup_records) % 16 == 0:
                print(json.dumps({"phase": "warmup", "completed": len(warmup_records),
                                  "planned": shape.histories,
                                  "elapsed_s": time.perf_counter() - warmup_epoch}), flush=True)
    if warmup_reference:
        warmup_records = warmup_reference
    write_json(run_dir / "warmup-records.json", [asdict(record) for record in warmup_records])
    warmup_ok = all(record.http_status == 200 and record.error is None for record in warmup_records)
    if len(warmup_records) != shape.histories or not warmup_ok:
        run_config["status"] = "warmup_failed"
        write_json(run_dir / "run-config.json", run_config)
        print(f"Warmup failed; evidence preserved in {run_dir}", file=sys.stderr)
        return 2

    if args.decode_warmup_tokens:
        if not 1 <= args.decode_warmup_tokens <= shape.output_tokens:
            raise SystemExit("decode warmup must be between 1 and formal output length")
        compile_payloads = []
        for history_id in range(shape.histories):
            prompt = prefix_tokens(history_id, shape.prefix_tokens, corpus) + branch_tokens(
                history_id, shape.branch_offset + 17, shape.new_tokens, corpus)
            sha = token_hash(prompt)
            if sha in {formal_payloads[(history_id, ordinal)][1] for ordinal in (0, 1)}:
                raise SystemExit("decode warmup suffix collides with formal prompt")
            compile_payloads.append((make_payload(args.model, prompt, args.decode_warmup_tokens,
                                                 shape.seed), sha))
        compile_records = []
        compile_epoch = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=shape.max_inflight) as pool:
            futures = [pool.submit(perform_request, url=args.url, api_key=api_key,
                payload=payload, phase="decode_warmup", history_id=hid, request_ordinal=-3,
                dp_rank=hid % args.dp_size, prompt_sha256=sha,
                expected_prompt_tokens=shape.prefix_tokens + shape.new_tokens,
                epoch=compile_epoch, timeout_s=args.timeout, rank_header=rank_header)
                for hid, (payload, sha) in enumerate(compile_payloads)]
            compile_records = [f.result() for f in concurrent.futures.as_completed(futures)]
        write_json(run_dir / "decode-warmup-records.json", [asdict(r) for r in compile_records])
        if not all(r.http_status == 200 and r.error is None
                   and r.completion_tokens == args.decode_warmup_tokens for r in compile_records):
            raise SystemExit("decode warmup failed; evidence retained")
        print(json.dumps({"phase": "decode_warmup", "completed": len(compile_records),
                          "elapsed_s": time.perf_counter()-compile_epoch}), flush=True)

    if args.reload_gate:
        metrics_url = args.url.rsplit("/v1/", 1)[0] + "/metrics"

        def fetch_metrics() -> str:
            with urllib.request.urlopen(metrics_url, timeout=15) as response:
                return response.read().decode()

        def host_read_bytes(metrics: str) -> float:
            return sum(float(line.rsplit(" ", 1)[1]) for line in metrics.splitlines()
                       if line.startswith("vllm:kv_offload_total_bytes_total{")
                       and 'transfer_type="CPU_to_GPU"' in line)

        before = fetch_metrics()
        (run_dir / "gate-metrics-before.txt").write_text(before)
        gate_records = []
        gate_epoch = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.dp_size) as pool:
            futures = []
            for history_id in range(min(8, shape.histories)):
                prompt = prefix_tokens(history_id, shape.prefix_tokens, corpus) + branch_tokens(
                    history_id, shape.branch_offset + 6001, shape.new_tokens, corpus
                )
                futures.append(pool.submit(
                    perform_request, url=args.url, api_key=api_key,
                    payload=make_payload(args.model, prompt, 1, shape.seed),
                    phase="reload_gate", history_id=history_id, request_ordinal=-2,
                    dp_rank=history_id % args.dp_size, prompt_sha256=token_hash(prompt),
                    expected_prompt_tokens=len(prompt), epoch=gate_epoch,
                    timeout_s=args.timeout, rank_header=rank_header,
                ))
            for future in concurrent.futures.as_completed(futures):
                gate_records.append(future.result())
        after = fetch_metrics()
        (run_dir / "gate-metrics-after.txt").write_text(after)
        write_json(run_dir / "reload-gate-records.json", [asdict(r) for r in gate_records])
        gate_ok = all(r.http_status == 200 and r.error is None
                      and r.cached_tokens == shape.prefix_tokens for r in gate_records)
        read_bytes = host_read_bytes(after) - host_read_bytes(before)
        gate = {"cached_prefix_valid": gate_ok, "host_to_device_bytes": read_bytes,
                "host_reload_proven": read_bytes > 0,
                "passed": gate_ok}
        write_json(run_dir / "reload-gate-summary.json", gate)
        print(json.dumps({"phase": "reload_gate", **gate}), flush=True)
        if not gate["passed"]:
            run_config["status"] = "reload_gate_failed"
            write_json(run_dir / "run-config.json", run_config)
            return 4

    metrics_url = args.url.rsplit("/v1/", 1)[0] + "/metrics"
    def save_metrics(label: str) -> None:
        try:
            with urllib.request.urlopen(metrics_url, timeout=15) as response:
                (run_dir / (label + ".txt")).write_bytes(response.read())
        except Exception as exc:
            write_json(run_dir / (label + "-error.json"), {"error": repr(exc)})
    service_log = Path(run_config["service_run"]) / "service.log"
    log_start = service_log.stat().st_size if service_log.exists() else None
    save_metrics("formal-metrics-before")
    run_config["status"] = "formal_running"
    run_config["formal_started_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    write_json(run_dir / "run-config.json", run_config)
    epoch = time.perf_counter()
    formal_records: list[RequestRecord] = []
    partial_records_path = run_dir / "formal-records.partial.jsonl"
    with partial_records_path.open("w", buffering=1) as partial_stream, \
        concurrent.futures.ThreadPoolExecutor(max_workers=shape.max_inflight) as pool:
        inflight: dict[concurrent.futures.Future[RequestRecord], tuple[int, int]] = {}

        def submit(history_id: int, ordinal: int) -> None:
            payload, prompt_sha = formal_payloads[(history_id, ordinal)]
            future = pool.submit(
                perform_request,
                url=args.url,
                api_key=api_key,
                payload=payload,
                phase="formal",
                history_id=history_id,
                request_ordinal=ordinal,
                dp_rank=history_id % args.dp_size,
                prompt_sha256=prompt_sha,
                expected_prompt_tokens=shape.prefix_tokens + shape.new_tokens,
                epoch=epoch,
                timeout_s=args.timeout,
                rank_header=rank_header,
            )
            inflight[future] = (history_id, ordinal)

        for history_id in range(shape.histories):
            submit(history_id, 0)
        while inflight:
            done, _ = concurrent.futures.wait(
                inflight, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                history_id, ordinal = inflight.pop(future)
                record = future.result()
                formal_records.append(record)
                partial_stream.write(json.dumps(asdict(record), sort_keys=True) + "\n")
                if len(formal_records) % 8 == 0:
                    print(json.dumps({"phase": "formal", "completed": len(formal_records),
                                      "planned": shape.formal_requests,
                                      "elapsed_s": time.perf_counter() - epoch,
                                      "cache_misses": sum(r.cached_tokens != shape.prefix_tokens
                                                          for r in formal_records)}), flush=True)
                if ordinal == 0:
                    submit(history_id, 1)
    formal_wall_s = time.perf_counter() - epoch
    save_metrics("formal-metrics-after")
    if log_start is not None:
        with service_log.open("rb") as log:
            log.seek(log_start)
            (run_dir / "formal-service-log.txt").write_bytes(log.read())
    write_json(run_dir / "formal-records.json", [asdict(record) for record in formal_records])
    summary = summarize(formal_records, shape, formal_wall_s)
    measurement_valid = summary["valid_primary_result"]
    summary["purpose"] = run_config["purpose"]
    if args.diagnostic:
        summary["valid_measurement"] = measurement_valid
        summary["valid_primary_result"] = False
    write_json(run_dir / "summary.json", summary)
    run_config["status"] = (
        "diagnostic_complete" if args.diagnostic and measurement_valid
        else "valid" if summary["valid_primary_result"] else "invalid"
    )
    write_json(run_dir / "run-config.json", run_config)
    print(json.dumps({"run_dir": str(run_dir), "summary": summary}, indent=2))
    return 0 if measurement_valid else 3


if __name__ == "__main__":
    raise SystemExit(main())
