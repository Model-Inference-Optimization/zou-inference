"""Compare two official AgentX ledgers using the runner's measurement origin."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import quantiles
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_full_benchmark_suite import audit_directory, compare, number, succeeded

REFERENCE = ROOT / (
    "results/candidate-cap128-reserve2g-20261123T014437Z-b9b6681e0665/agentx-all-levels"
)
METRICS = (
    "output_tps_window",
    "output_tps_with_drain",
    "completed_by_240_s",
    "main_ttft_p95_s",
    "token_weighted_cache_hit_percent",
    "formal_requests_ok",
    "formal_requests_failed",
    "nonmeasured_requests_failed",
)


def summarize(path, audit):
    rows_by_load = defaultdict(list)
    with (path / "requests.jsonl").open() as ledger:
        for line in ledger:
            if line.strip():
                row = json.loads(line)
                if row.get("measured") is True and succeeded(row):
                    rows_by_load[row["point"]].append(row)
    with (path / "result.json").open() as result_file:
        result = json.load(result_file)
    url = result.get("request", {}).get("url") or result.get("config", {}).get("api", {}).get("url")
    points = {}
    for point in audit["points"]:
        rows = rows_by_load[point["load"]]
        origin = point["official"]["agg"].get("warmup_elapsed_s")
        timings_known = number(origin) and all(
            number(row.get("start")) and row["start"] >= origin and number(row.get("e2e"))
            for row in rows
        )
        completed = (
            Counter(row["tag"] for row in rows if row["start"] + row["e2e"] <= origin + 240)
            if timings_known else None
        )
        cache_hit = point["recomputed_token_weighted_cache_hit"]
        tags = point["official"]["by_tag"] or {}
        main_ttft = tags.get("agentx-main", {}).get("ttft_p95")
        if main_ttft is None:
            main_rows = [row for row in rows if row["tag"] == "agentx-main"]
            samples = [row.get("ttft") for row in main_rows]
            if samples and all(number(sample) for sample in samples):
                main_ttft = (
                    quantiles(samples, n=20, method="inclusive")[18]
                    if len(samples) > 1 else samples[0]
                )
        points[point["concurrency"]] = {
            "output_tps_window": point["window_accounting"]["reported_output_tps_window"],
            "output_tps_with_drain": point["full_accounting"]["reported_output_tps"],
            "completed_by_240_s": sum(completed.values()) if completed is not None else None,
            "completed_by_240_s_by_tag": dict(completed) if completed is not None else None,
            "main_ttft_p95_s": main_ttft,
            "token_weighted_cache_hit_percent": 100 * cache_hit if cache_hit is not None else None,
            "formal_requests_ok": point["formal"]["requests_ok"],
            "formal_requests_failed": point["formal"]["requests_err"],
            "nonmeasured_requests_failed": point["nonmeasured"]["requests_err"],
            "formal_errors_by_kind": point["formal"]["errors_by_kind"],
            "nonmeasured_errors_by_kind": point["nonmeasured"]["errors_by_kind"],
        }
    return urlsplit(url).hostname if url else None, points


def read_c64_turns(directory, audit, cutoffs):
    point = next((point for point in audit["points"] if point["concurrency"] == 64), None)
    if point is None:
        raise ValueError(f"C64 point missing in {directory}")
    origin = point["official"]["agg"].get("warmup_elapsed_s")
    duration = point["official"]["agg"].get("measurement_duration_s")
    if not number(origin) or not number(duration) or max(cutoffs) > duration:
        raise ValueError(f"Invalid C64 timing or cutoff beyond measurement in {directory}")

    turns = {}
    with (directory / "requests.jsonl").open() as ledger:
        for line in ledger:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("measured") is not True or row["point"] != point["load"] or not succeeded(row):
                continue
            key = tuple(row.get(name) for name in ("session", "turn", "tag", "expected_isl", "target_osl"))
            if any(value is None for value in key) or key in turns:
                raise ValueError(f"Missing or duplicate C64 turn identity in {directory}")
            start, e2e = row.get("start"), row.get("e2e")
            if not number(start) or start < origin or not number(e2e) or e2e < 0:
                raise ValueError(f"Missing C64 request timing in {directory}")
            input_tokens, cached_tokens = row.get("in_tokens"), row.get("cached_tokens")
            usage_known = (
                row.get("input_usage_known") is True and row.get("cache_usage_known") is True
                and type(input_tokens) is int and type(cached_tokens) is int
                and 0 <= cached_tokens <= input_tokens
            )
            turns[key] = start + e2e - origin, input_tokens, cached_tokens, usage_known
    if len(turns) != point["formal"]["requests_ok"]:
        raise ValueError(f"C64 turn count differs from the audited ledger in {directory}")
    return turns


def compare_c64_turns(reference, candidate, cutoffs):
    windows = []
    for cutoff in sorted(set(cutoffs)):
        left = {key for key, turn in reference.items() if turn[0] <= cutoff}
        right = {key for key, turn in candidate.items() if turn[0] <= cutoff}
        common = left & right
        usable = {key for key in common if reference[key][3] and candidate[key][3]}
        equal_input = {key for key in usable if reference[key][1] == candidate[key][1]}
        input_tokens = sum(reference[key][1] for key in equal_input)
        reference_cached = sum(reference[key][2] for key in equal_input)
        candidate_cached = sum(candidate[key][2] for key in equal_input)
        delta = candidate_cached - reference_cached
        windows.append({
            "elapsed_s": cutoff,
            "reference_completed": len(left),
            "candidate_completed": len(right),
            "shared_turns": len(common),
            "shared_turns_with_known_usage": len(usable),
            "shared_turns_with_equal_input": len(equal_input),
            "equal_input_tokens": input_tokens,
            "reference_cached_tokens": reference_cached,
            "candidate_cached_tokens": candidate_cached,
            "cached_tokens_delta": delta,
            "cache_hit_delta_percentage_points": 100 * delta / input_tokens if input_tokens else None,
        })
    return {
        "turn_identity": ["session", "turn", "tag", "expected_isl", "target_osl"],
        "note": ("Compares successful requests completed by each cutoff, with cache totals from "
                 "shared turns with equal billed input lengths. Actual prompts can differ across runs."),
        "windows": windows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--c64-matched-turns", nargs="+", type=float, metavar="SECONDS",
                        help="Compare cache reuse for matching C64 turns completed by each cutoff")
    args = parser.parse_args()
    if args.c64_matched_turns and any(not number(cutoff) or cutoff <= 0 for cutoff in args.c64_matched_turns):
        parser.error("C64 cutoffs must be finite and positive")
    candidate_path, reference_path = args.candidate.resolve(), args.reference.resolve()
    candidate_audit = audit_directory(candidate_path)
    reference_audit = audit_directory(reference_path)
    candidate_host, candidate_points = summarize(candidate_path, candidate_audit)
    reference_host, reference_points = summarize(reference_path, reference_audit)
    comparison = compare(candidate_audit, reference_audit)
    points = []
    for point in comparison["points"]:
        concurrency = point["concurrency"]
        candidate = candidate_points[concurrency]
        reference = reference_points.get(concurrency)
        delta = {
            field: candidate[field] - reference[field]
            for field in METRICS
            if point["eligible"] and reference is not None
            and number(candidate[field]) and number(reference[field])
        }
        points.append({
            "concurrency": concurrency,
            "eligible": point["eligible"],
            "reason": point["reason"],
            "reference": reference,
            "candidate": candidate,
            "delta": delta,
            "formal_window_throughput_delta_percent": point["delta_percent"],
        })
    report = {
        "reference": str(reference_path),
        "candidate": str(candidate_path),
        "reference_job": reference_audit["job_id"],
        "candidate_job": candidate_audit["job_id"],
        "reference_audit_passed": reference_audit["passed"],
        "candidate_audit_passed": candidate_audit["passed"],
        "same_workload_contract": comparison["same_workload_contract"],
        "reference_gateway_host": reference_host,
        "candidate_gateway_host": candidate_host,
        "same_gateway_host": candidate_host == reference_host if candidate_host and reference_host else None,
        "points": points,
    }
    if args.c64_matched_turns:
        if not comparison["same_workload_contract"]:
            parser.error("The matched turn diagnostic requires the same workload contract")
        try:
            left = read_c64_turns(reference_path, reference_audit, args.c64_matched_turns)
            right = read_c64_turns(candidate_path, candidate_audit, args.c64_matched_turns)
        except ValueError as exc:
            parser.error(str(exc))
        report["c64_matched_turns"] = compare_c64_turns(left, right, args.c64_matched_turns)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
