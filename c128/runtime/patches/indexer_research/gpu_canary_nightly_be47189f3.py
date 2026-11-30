#!/usr/bin/env python3
"""Nightly be47189f3 SM120 K3 actual-metadata indexer canary; --execute opts in.

Does not install the capability patch or modify vLLM/model/harness state.
The default plan path uses only the Python standard library.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

EXPECTED_ENV = TASK_NIGHTLY = Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3")
MAX_COMPRESSED_LEN = 33024
PAGE_SIZE = 64
NUM_HEADS = 64
HEAD_DIM = 128
TOP_K = 512
ATOL = 2e-4
RTOL = 2e-5
TASK_ROOT = Path("/home/zoujiarui/aiinfra/task3")


def cases():
    return [
        {"name": "c1_k3_long", "qlens": [4], "ends": [131072]},
        {"name": "c32_k3_long", "qlens": [4] * 32,
         "ends": [132096 - (i * 137) % 5100 for i in range(32)]},
        {"name": "ragged_k3_long", "qlens": [0, 1, 3, 4, 2, 1],
         "ends": [0, 126977, 127007, 132096, 129027, 128001]},
        {"name": "page_and_topk_boundaries", "qlens": [0, 1, 3, 4, 4, 4, 4, 4],
         "ends": [0, 1, 255, 256, 261, 2047, 2048, 2053]},
        {"name": "zero_query_dummy", "qlens": [0, 0, 0], "ends": [0, 0, 0]},
    ]


def row_spec(case, padded_rows=None, mutate=False):
    qlens = list(case["qlens"])
    ends = list(case["ends"])
    if mutate:
        first = next((i for i, n in enumerate(qlens) if n), None)
        if first is not None:
            qlens[first] -= 1
        ends = [max(n, end - 5) for n, end in zip(qlens, ends)]
    rows = []
    for owner, (qlen, end) in enumerate(zip(qlens, ends)):
        if end < qlen or end > 4 * MAX_COMPRESSED_LEN:
            raise ValueError("invalid uncompressed sequence extent")
        rows.extend((owner, (end - qlen + j + 1) // 4) for j in range(qlen))
    real_rows = len(rows)
    padded_rows = padded_rows or (1 if real_rows == 0 else max(8, (real_rows + 7) // 8 * 8))
    if padded_rows < real_rows:
        raise ValueError("graph bucket too small")
    rows.extend((len(qlens) + i, 0) for i in range(padded_rows - real_rows))
    return {"owners": [r[0] for r in rows], "lengths": [r[1] for r in rows],
            "real_rows": real_rows, "rows": padded_rows,
            "uncompressed_max": max(ends, default=0), "qlens": qlens,
            "table_shift": 1 if mutate else 0}


def plan():
    return {
        "gpu_execution": False,
        "patch_activation": False,
        "scope": "actual vLLM _indexer_decode_metadata_kernel + compression + own nightly DeepGEMM FP32 logits + persistent_topk",
        "device_constraint": "CUDA_VISIBLE_DEVICES=4,5,6,7; one idle selected device",
        "shape": {"heads": NUM_HEADS, "dim": HEAD_DIM, "page": PAGE_SIZE,
                  "topk": TOP_K, "compressed_max": MAX_COMPRESSED_LEN,
                  "kv_page_outer_stride_multiplier": 3},
        "tolerances": {"atol": ATOL, "rtol": RTOL,
                       "topk": "exact per-row sorted sets; valid prefixes only"},
        "cases": [{**case, "initial": row_spec(case),
                   "graph_mutation": row_spec(case, row_spec(case)["rows"], True)}
                  for case in cases()],
        "timing_scope": "both paths: actual row metadata + compression + scheduler + FP32 logits + persistent_topk; not model/E2E",
        "profile": "vllm-nightly-be47189f3",
        "logits_dtype": "torch.float32",
        "native_next_n": 1,
        "K3_queries_per_request": 4,
    }


def ensure_idle(logical_device):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "4,5,6,7":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES exactly to 4,5,6,7")
    physical = str(4 + logical_device)
    p = subprocess.run(
        ["nvidia-smi", "-i", physical, "--query-compute-apps=gpu_uuid,pid",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=15,
    )
    active = [s for s in p.stdout.splitlines() if s.strip() and "No running" not in s]
    if active:
        raise RuntimeError(f"GPU {physical} is busy; no GPU import or allocation was attempted")
    return {"physical_device": int(physical), "logical_device": logical_device,
            "idle_check": "no active compute processes before importing torch"}


def execute(args, report, save):
    if Path(sys.prefix).resolve() != EXPECTED_ENV.resolve():
        raise RuntimeError(f"Use the pinned nightly interpreter: {EXPECTED_ENV / 'bin/python'}")
    report["device_check"] = ensure_idle(args.device)
    import torch
    import vllm
    from vllm import _custom_ops  # Registers torch.ops._C.persistent_topk.
    from vllm.utils import deep_gemm as dg
    from vllm.v1.attention.ops.metadata import _indexer_decode_metadata_kernel
    from sm120_varlen_b12x_ep0_k3_nightly_be47189f3 import EXPECTED_SOURCES
    from sm120_varlen_overlay_core import verify_sources
    import triton

    torch.cuda.set_device(args.device)
    prop = torch.cuda.get_device_properties(args.device)
    if (prop.major, prop.minor) != (12, 0):
        raise RuntimeError(f"Expected SM120, got SM{prop.major}{prop.minor}")
    device = torch.device("cuda", args.device)
    vllm_root = Path(vllm.__file__).resolve().parent
    if vllm_root != EXPECTED_ENV / "lib/python3.12/site-packages/vllm":
        raise RuntimeError("An overlay shadowed the pinned nightly vLLM")
    source_hashes = verify_sources(vllm_root, EXPECTED_SOURCES)
    import inspect
    if "logits_dtype" not in inspect.signature(dg.fp8_fp4_paged_mqa_logits).parameters:
        raise RuntimeError("Expected the nightly logits_dtype ABI")
    source_files = list(EXPECTED_SOURCES)
    report["runtime"] = {"torch": torch.__version__, "cuda": torch.version.cuda,
                         "vllm": vllm.__version__,
                         "device_name": prop.name, "num_sms": prop.multi_processor_count,
                         "deep_gemm_wrapper": str(Path(dg.__file__).resolve()),
                         "source_sha256": {f: hashlib.sha256((vllm_root / f).read_bytes()).hexdigest()
                                           for f in source_files}}
    torch.manual_seed(20261112)
    report["gpu_execution"] = True
    report["case_results"] = []
    save()

    for case in cases():
        spec = row_spec(case)
        rows, owners_count = spec["rows"], len(case["qlens"])
        num_pages = MAX_COMPRESSED_LEN // PAGE_SIZE
        physical_pages = owners_count * num_pages
        payload_bytes = PAGE_SIZE * (HEAD_DIM + 4)
        # The kernel consumes planar [FP8 values | FP32 scales] inside each
        # page. Extra outer-page stride reproduces a real cache slab view.
        backing = torch.full((physical_pages, payload_bytes * 3), 0xA5,
                             dtype=torch.uint8, device=device)
        page_bytes = backing[:, :payload_bytes]
        kv = page_bytes.view(physical_pages, PAGE_SIZE, 1, HEAD_DIM + 4)
        for start in range(0, physical_pages, 256):
            stop = min(physical_pages, start + 256)
            values = torch.randn((stop - start, PAGE_SIZE * HEAD_DIM), device=device)
            values = values.clamp(-4, 4).to(torch.float8_e4m3fn)
            page_bytes[start:stop, :PAGE_SIZE * HEAD_DIM].copy_(values.view(torch.uint8))
            scales = torch.rand((stop - start, PAGE_SIZE), device=device) * 0.15 + 0.02
            page_bytes[start:stop, PAGE_SIZE * HEAD_DIM:].view(torch.float32).copy_(scales)
        q = torch.randn((rows, 1, NUM_HEADS, HEAD_DIM), device=device)
        q = q.clamp(-4, 4).to(torch.float8_e4m3fn)
        weights = torch.rand((rows, NUM_HEADS), device=device) / NUM_HEADS
        lengths = torch.empty((rows, 1), dtype=torch.int32, device=device)
        owners = torch.empty((rows,), dtype=torch.int32, device=device)
        tables = torch.empty((rows, num_pages), dtype=torch.int32, device=device)
        outputs = [torch.empty((rows, TOP_K), dtype=torch.int32, device=device) for _ in range(2)]
        workspaces = [torch.empty((1024 * 1024,), dtype=torch.uint8, device=device) for _ in range(2)]
        # Always-valid host maximum, constant across graph replay. The runtime
        # supplies the uncompressed model sequence extent for this argument.
        host_max_seq_len = 4 * MAX_COMPRESSED_LEN
        query_starts = torch.empty((owners_count + 1,), dtype=torch.int32, device=device)
        request_ends = torch.empty((owners_count,), dtype=torch.int32, device=device)
        request_tables = torch.empty((owners_count, num_pages), dtype=torch.int32, device=device)
        capacity = rows + 256
        uncompressed_lengths = torch.empty((capacity,), dtype=torch.int32, device=device)
        decode_lengths = torch.empty((rows,), dtype=torch.int32, device=device)
        per_request_lengths = torch.empty((owners_count,), dtype=torch.int32, device=device)

        def update_inputs(current):
            starts = [0]
            for n in current["qlens"]:
                starts.append(starts[-1] + n)
            query_starts.copy_(torch.tensor(starts, dtype=torch.int32, device=device))
            # Recover uncompressed causal end from the case's live variant.
            ends = list(case["ends"])
            if current["table_shift"]:
                ends = [max(n, end - 5) for n, end in zip(current["qlens"], ends)]
            request_ends.copy_(torch.tensor(ends, dtype=torch.int32, device=device))
            request_tables.copy_(torch.tensor([
                [owner * num_pages + (i + current["table_shift"]) % num_pages
                 for i in range(num_pages)] for owner in range(owners_count)
            ], dtype=torch.int32, device=device))
            # Poison all generated metadata. Replays must rewrite it; no stale
            # padding/owner/page state is permitted to survive the next step.
            lengths.fill_(123456)
            owners.fill_(-77)
            tables.fill_(-77)
            decode_lengths.fill_(-77)
            per_request_lengths.fill_(-77)
            uncompressed_lengths.fill_(123456)

        def prepare_metadata():
            if spec["real_rows"] == 0:
                # The overlay's exact one-row empty decode partition.
                uncompressed_lengths[:1].zero_()
                tables[:1].zero_()
                owners[:1].fill_(owners_count)
                decode_lengths[:1].fill_(1)
                per_request_lengths.zero_()
            else:
                grid = max(owners_count, rows + triton.cdiv(capacity - rows, 256))
                _indexer_decode_metadata_kernel[(grid,)](
                    query_starts, request_ends, request_tables,
                    uncompressed_lengths, tables, decode_lengths, owners,
                    per_request_lengths, owners_count, rows, capacity,
                    request_tables.stride(0), tables.stride(0),
                    BLOCK_COLS=num_pages, num_warps=4,
                )
            # Matches the builder's in-place V4 context compression.
            torch.div(uncompressed_lengths[:rows].view(rows, 1), 4,
                      rounding_mode="floor", out=lengths)

        def path(varlen):
            prepare_metadata()
            idx = int(varlen)
            kwargs = {"indices": owners} if varlen else {}
            metadata = dg.get_paged_mqa_logits_metadata(
                lengths, PAGE_SIZE, prop.multi_processor_count, **kwargs)
            logits = dg.fp8_fp4_paged_mqa_logits(
                (q, None), kv, weights, lengths, tables, metadata,
                max_model_len=MAX_COMPRESSED_LEN,
                logits_dtype=torch.float32, **kwargs)
            torch.ops._C.persistent_topk(logits, lengths, outputs[idx],
                                        workspaces[idx], TOP_K, host_max_seq_len)
            return logits, outputs[idx], metadata

        def compare(old, new, current, label):
            torch.cuda.synchronize(device)
            a, b = old[0].float().cpu(), new[0].float().cpu()
            ai, bi = old[1].cpu(), new[1].cpu()
            max_abs = max_rel = 0.0
            errors = []
            got_lengths = lengths.view(-1).cpu().tolist()
            got_owners = owners.cpu().tolist()
            if got_lengths != current["lengths"]:
                errors.append("actual metadata context lengths differ from CPU causal contract")
            if got_owners != current["owners"]:
                errors.append("actual metadata request owners differ from CPU contract")
            if decode_lengths.cpu().tolist() != [1] * rows:
                errors.append("actual metadata decode lengths differ")
            if per_request_lengths.cpu().tolist() != current["qlens"]:
                errors.append("actual per-request query lengths differ")
            got_tables = tables.cpu()
            for row in range(rows):
                if row >= current["real_rows"]:
                    if bool((got_tables[row] != 0).any()):
                        errors.append(f"padding row {row}: block table not zeroed")
                else:
                    owner = current["owners"][row]
                    expected_table = torch.tensor([
                        owner * num_pages + (i + current["table_shift"]) % num_pages
                        for i in range(num_pages)], dtype=torch.int32)
                    if not torch.equal(got_tables[row], expected_table):
                        errors.append(f"row {row}: request page table differs")
            if spec["real_rows"] != 0 and bool((uncompressed_lengths[rows:] != 0).any()):
                errors.append("metadata capacity tail not cleared")
            for row, limit in enumerate(current["lengths"]):
                av, bv = a[row, :limit], b[row, :limit]
                if limit:
                    if not bool(torch.isfinite(av).all() and torch.isfinite(bv).all()):
                        errors.append(f"row {row}: nonfinite valid logits")
                    delta = (av - bv).abs()
                    max_abs = max(max_abs, delta.max().item())
                    max_rel = max(max_rel, (delta / av.abs().clamp_min(1e-6)).max().item())
                    if not torch.allclose(av, bv, atol=ATOL, rtol=RTOL):
                        errors.append(f"row {row}: valid logits differ")
                aset = torch.sort(ai[row]).values
                bset = torch.sort(bi[row]).values
                if not torch.equal(aset, bset):
                    errors.append(f"row {row}: topk set differs")
                for name, selected in (("baseline", ai[row]), ("varlen", bi[row])):
                    valid = selected[selected >= 0]
                    if valid.numel() != min(TOP_K, limit):
                        errors.append(f"row {row}: {name} wrong selected count")
                    if valid.numel() and (valid.max().item() >= limit or torch.unique(valid).numel() != valid.numel()):
                        errors.append(f"row {row}: {name} invalid or duplicate index")
                    if bool((selected[selected < 0] != -1).any()):
                        errors.append(f"row {row}: {name} invalid padding sentinel")
            result = {"phase": label, "passed": not errors, "max_abs": max_abs,
                      "max_relative": max_rel, "errors": errors,
                      "valid_columns_compared": sum(current["lengths"])}
            return result

        case_result = {"name": case["name"], "rows": rows,
                       "kv_stride": list(kv.stride()), "phases": []}
        report["case_results"].append(case_result)
        save()
        update_inputs(spec)
        warm_stream = torch.cuda.Stream(device=device)
        warm_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(warm_stream):
            for _ in range(3):
                old, new = path(False), path(True)
        torch.cuda.current_stream(device).wait_stream(warm_stream)
        eager_result = compare(old, new, spec, "eager")
        case_result["phases"].append(eager_result)
        save()
        if not eager_result["passed"]:
            raise AssertionError(f"{case['name']}: eager comparison failed")
        old_graph, new_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(old_graph):
            old_captured = path(False)
        with torch.cuda.graph(new_graph):
            new_captured = path(True)
        for phase, current in (("graph_initial", spec),
                               ("graph_changed_bounds_owners_pages", row_spec(case, rows, True)),
                               ("graph_restored", spec)):
            update_inputs(current)
            old_graph.replay()
            new_graph.replay()
            result = compare(old_captured, new_captured, current, phase)
            case_result["phases"].append(result)
            save()
            if not result["passed"]:
                raise AssertionError(f"{case['name']}: {phase} comparison failed")
        timing = {}
        for name, graph in (("baseline", old_graph), ("varlen", new_graph)):
            for _ in range(5):
                graph.replay()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.replays):
                graph.replay()
            end.record()
            end.synchronize()
            timing[name + "_ms"] = start.elapsed_time(end) / args.replays
        timing["replays"] = args.replays
        timing["scope"] = "metadata + paged MQA + persistent_topk CUDA graph; synthetic inputs"
        case_result["timing"] = timing
        case_result["passed"] = True
        save()
        print(json.dumps(case_result, ensure_ascii=False), flush=True)
        del old_graph, new_graph, old_captured, new_captured, old, new
        del backing, page_bytes, kv, q, weights, lengths, owners, tables, outputs, workspaces
        del query_starts, request_ends, request_tables, uncompressed_lengths
        del decode_lengths, per_request_lengths
        torch.cuda.synchronize(device)
    report["passed"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run on one idle SM120 GPU")
    parser.add_argument("--self-test", action="store_true", help="CPU-only plan and source-profile checks")
    parser.add_argument("--plan", action="store_true", help="Print the CPU-only plan (default)")
    parser.add_argument("--device", type=int, choices=range(4), default=0)
    parser.add_argument("--replays", type=int, default=30)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.execute and args.plan:
        parser.error("--plan and --execute are mutually exclusive")
    if not 1 <= args.replays <= 200:
        parser.error("--replays must be between 1 and 200")
    report = plan()
    if args.self_test:
        from sm120_varlen_overlay_core import verify_sources
        from sm120_varlen_b12x_ep0_k3_nightly_be47189f3 import EXPECTED_SOURCES
        assert cases()[1]["qlens"] == [4] * 32
        for case in cases():
            a=row_spec(case); b=row_spec(case,a["rows"],True)
            assert len(a["owners"]) == a["rows"] == len(a["lengths"])
            assert len(b["owners"]) == a["rows"]
            assert max(case["qlens"]) <= 4
        zero=row_spec(cases()[-1])
        assert zero["rows"] == 1 and zero["lengths"] == [0] and zero["owners"] == [3]
        verify_sources(EXPECTED_ENV/"lib/python3.12/site-packages/vllm",EXPECTED_SOURCES)
        assert "torch" not in sys.modules and "vllm" not in sys.modules
        print(json.dumps({"passed":True,"CPU_only":True,"cases":len(cases()),"nightly_source_hashes":len(EXPECTED_SOURCES),"GPU_validation":False}))
        return 0
    if not args.execute:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = (args.output or TASK_ROOT / "results" / ("indexer-nightly-k3-canary-" + stamp)).resolve()
    if not output.is_relative_to((TASK_ROOT / "results").resolve()):
        parser.error("GPU results must stay under task3/results")
    output.mkdir(parents=True, exist_ok=False)
    report["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["started_utc"] = stamp
    report["passed"] = False

    def save():
        tmp = output / "report.json.tmp"
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(output / "report.json")

    save()
    try:
        execute(args, report, save)
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc),
                           "traceback": traceback.format_exc()}
        save()
        print(report["error"]["traceback"], file=sys.stderr)
        print(f"FAIL: {output / 'report.json'}", file=sys.stderr)
        return 1
    save()
    print(f"PASS: {output / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
