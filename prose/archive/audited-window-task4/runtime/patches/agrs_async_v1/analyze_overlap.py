"""Read Chrome traces; measure GPU interval intersections without using a GPU."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import re
import statistics


def union(spans):
    result = []
    for lo, hi in sorted(spans):
        if result and lo <= result[-1][1]:
            result[-1][1] = max(result[-1][1], hi)
        else:
            result.append([lo, hi])
    return result


def intersection_duration(left, right):
    i = j = 0
    duration = 0.0
    while i < len(left) and j < len(right):
        a, b = left[i], right[j]
        duration += max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
        if a[1] < b[1]:
            i += 1
        else:
            j += 1
    return duration


def analyze(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as file:
            events = json.load(file)["traceEvents"]
    else:
        events = json.loads(path.read_text())["traceEvents"]
    kernels = [e for e in events if e.get("cat") == "kernel" and e.get("dur", 0) > 0]
    result = []
    devices = sorted({(e.get("pid"), e.get("args", {}).get("device")) for e in kernels}, key=str)
    for pid, device in devices:
        local = [e for e in kernels if (e.get("pid"), e.get("args", {}).get("device")) == (pid, device)]
        comm = [e for e in local if "nccl" in e["name"].lower()]
        gemm = [e for e in local if re.search(r"gemm|sgemm|hgemm|mma", e["name"], re.I) and e not in comm]
        intervals = lambda seq: [(e["ts"], e["ts"] + e["dur"]) for e in seq]
        c, g = union(intervals(comm)), union(intervals(gemm))
        comm_us, gemm_us = sum(hi - lo for lo, hi in c), sum(hi - lo for lo, hi in g)
        overlap = intersection_duration(c, g)
        pairs = sum(min(hi, b) > max(lo, a) for lo, hi in intervals(comm) for a, b in intervals(gemm))
        result.append({
            "trace": str(path), "pid": pid, "device": device,
            "comm_kernels": len(comm), "gemm_kernels": len(gemm),
            "comm_union_us": round(comm_us, 3), "gemm_union_us": round(gemm_us, 3),
            "comm_gemm_overlap_us": round(overlap, 3), "overlapping_kernel_pairs": pairs,
            "comm_time_overlapped_percent": 100 * overlap / comm_us if comm_us else 0,
            "gemm_time_overlapped_percent": 100 * overlap / gemm_us if gemm_us else 0,
            "comm_streams": sorted({e["args"]["stream"] for e in comm}),
            "gemm_streams": sorted({e["args"]["stream"] for e in gemm}),
            "comm_kernel_duration_us": {
                "min": min((e["dur"] for e in comm), default=0),
                "median": statistics.median([e["dur"] for e in comm]) if comm else 0,
                "max": max((e["dur"] for e in comm), default=0),
            },
            "limitation": "temporal kernel overlap includes NCCL waiting; it does not prove useful transfer or model speedup",
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        assert union([(1, 3), (2, 4), (7, 8)]) == [[1, 4], [7, 8]]
        assert intersection_duration([[1, 4], [7, 8]], [[2, 3], [3.5, 9]]) == 2.5
    output = []
    for path in args.paths:
        candidates = sorted({*path.glob("*.trace.json"), *path.glob("*.trace.json.gz")}) if path.is_dir() else [path]
        for candidate in candidates:
            output.extend(analyze(candidate))
    text = json.dumps(output, indent=2)
    print(text)
    if args.output:
        with args.output.open("x") as file:
            file.write(text + "\n")


if __name__ == "__main__":
    main()
