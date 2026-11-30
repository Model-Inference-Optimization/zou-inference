"""Compare the AgentX C64 historical and candidate ledgers on the formal time origin."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_full_benchmark_suite import succeeded

HISTORICAL = ROOT / "results/candidate-006-indexer-call-cap256-workload-router-expandable-cumem-20261120T233254Z-2431fe75b51b/direct-transport-v2"
CONTRACT_FIELDS = ("profile_sha256", "parameters_sha256", "runner_sha256", "assets_sha256")
POINT = "concurrency=64"


def c64_rows(ledger_path):
    with ledger_path.open() as ledger:
        rows = (json.loads(line) for line in ledger if line.strip())
        return [row for row in rows if row["point"] == POINT]


def summarize(result_path, ledger_path):
    result = json.loads(result_path.read_text())
    point, = [p for p in result["points"] if p["load"] == POINT]
    rows = c64_rows(ledger_path)
    formal = [r for r in rows if r["measured"]]
    warmup = [r for r in rows if not r["measured"]]
    ok = [r for r in formal if succeeded(r) and not r.get("error")]
    start = point["agg"]["warmup_elapsed_s"]
    early = Counter(r["tag"] for r in ok if r["start"] + r["e2e"] <= start + 240)
    assert min(r["start"] for r in formal) >= start
    tags = {}
    for tag in ("agentx-main", "agentx-sub"):
        group = [r for r in ok if r["tag"] == tag]
        prompt = sum(r["in_tokens"] for r in group)
        cached = sum(r["cached_tokens"] for r in group)
        tags[tag] = {
            "requests_ok": len(group), "requests_completed_by_240_s": early[tag],
            "input_tokens": prompt, "cached_tokens": cached,
            "cache_hit_rate": cached / prompt,
            "ttft_p95_s": point["by_tag"][tag]["ttft_p95"],
            "ttft_p95_linear_from_requests_s": statistics.quantiles(
                [r["ttft"] for r in group], n=20, method="inclusive"
            )[18],
        }
    total_output = sum(r["out_tokens"] for r in ok)
    total_input = sum(r["in_tokens"] for r in ok)
    total_cached = sum(r["cached_tokens"] for r in ok)
    output_tps = point["agg"]["output_tps"]
    cache_hit = point["agg"]["cache_hit"]
    assert len(formal) == point["requests_sent"] and len(ok) == point["requests_ok"]
    assert math.isclose(output_tps, total_output / point["window_s"], rel_tol=1e-8)
    assert math.isclose(cache_hit, total_cached / total_input, rel_tol=1e-8)
    return {
        "reported_valid": result["valid"],
        "contract": {k: result["benchmark"].get(k) for k in CONTRACT_FIELDS},
        "benchmark_parameters": result["benchmark"]["parameters"],
        "continuous_usage": result["config"]["api"]["continuous_usage"],
        "parameters": {k: result["request"][k] for k in (
            "seed", "warmup_requests_per_lane", "duration_s", "gpus", "concurrency",
        )},
        "formal_origin_s": start,
        "first_formal_request_lag_s": min(r["start"] for r in formal) - start,
        "requests_total": len(formal), "requests_ok": len(ok),
        "requests_failed": len(formal) - len(ok), "warmup_requests": len(warmup),
        "formal_errors_by_kind": dict(Counter(
            r.get("error_kind", "unknown") for r in formal if not succeeded(r) or r.get("error")
        )),
        "first_formal_failed_dispatch_s": min(
            (r["start"] - start for r in formal if not succeeded(r) or r.get("error")),
            default=None,
        ),
        "warmup_failures": sum(not succeeded(r) or bool(r.get("error")) for r in warmup),
        "requests_completed_by_240_s": sum(early.values()),
        "formal_output_tokens": total_output, "formal_input_tokens": total_input,
        "formal_cached_tokens": total_cached, "formal_cache_hit_rate": cache_hit,
        "output_tps_with_drain": output_tps, "formal_tps_window": point["agg"].get("output_tps_window"),
        "drain_elapsed_s": point["agg"]["drain_elapsed_s"],
        "by_tag": tags,
    }



def summarize_router_events(run, ledger_path, route_start=None):
    records = c64_rows(ledger_path)
    events_file, = sorted(run.glob("workload-snapshots/*/request-events.jsonl"))
    by_request = defaultdict(dict)
    with events_file.open() as stream:
        for line in stream:
            event = json.loads(line)
            request = by_request[event["request"]]
            if event["event"] in request:
                raise ValueError("Duplicate router event for a request")
            request[event["event"]] = event
    routes = sorted(
        (request for request in by_request.values() if "route" in request),
        key=lambda request: request["route"]["monotonic_ns"],
    )
    if route_start is None:
        route_start = len(routes) - len(records)
    routes = routes[route_start:]
    nonmeasured = sum(not row["measured"] for row in records)

    def total_cache(prefill):
        return prefill["actual_local_cached_tokens"] + prefill["actual_external_cached_tokens"]

    def match_cohort(routes, records):
        router_pairs = Counter(
            (request["route"]["prompt_tokens"], total_cache(request["prefill"]))
            for request in routes if "prefill" in request
        )
        benchmark_pairs = Counter(
            (row["in_tokens"], row["cached_tokens"])
            for row in records if succeeded(row) and not row.get("error")
        )
        return {
            "benchmark_requests": len(records), "router_requests": len(routes),
            "benchmark_successes": sum(benchmark_pairs.values()),
            "matching_prompt_and_cache_pairs": sum((router_pairs & benchmark_pairs).values()),
            "router_only_prefill_pairs": sum((router_pairs - benchmark_pairs).values()),
            "missing_success_pairs": sum((benchmark_pairs - router_pairs).values()),
            "router_requests_without_prefill": len(routes) - sum(router_pairs.values()),
        }

    formal_routes = routes[nonmeasured:]
    matches = {
        "warmup": match_cohort(routes[:nonmeasured], [r for r in records if not r["measured"]]),
        "formal": match_cohort(formal_routes, [r for r in records if r["measured"]]),
    }
    report = {"source": str(events_file), "first_router_index": route_start, "cohort_matches": matches}
    if any(
        cohort["missing_success_pairs"] or cohort["router_requests_without_prefill"]
        or not cohort["benchmark_successes"] <= cohort["router_requests"] <= cohort["benchmark_requests"]
        for cohort in matches.values()
    ):
        return report

    def aggregate(rows):
        prompt = sum(request["route"]["prompt_tokens"] for request in rows)
        local = sum(request["prefill"]["actual_local_cached_tokens"] for request in rows)
        external = sum(request["prefill"]["actual_external_cached_tokens"] for request in rows)
        predicted = sum(request["route"]["predicted_local_prefix_tokens"] for request in rows)
        gap = sum(max(0, request["route"]["predicted_local_prefix_tokens"] - total_cache(
            request["prefill"])) for request in rows)
        predicted_hits_but_zero_actual = sum(
            request["route"]["predicted_local_prefix_tokens"] >= 16384
            and total_cache(request["prefill"]) == 0 for request in rows
        )
        return {
            "requests": len(rows), "prompt_tokens": prompt, "local_cache_tokens": local,
            "external_cache_tokens": external, "predicted_local_cache_tokens": predicted,
            "predicted_minus_actual_positive_gap_tokens": gap,
            "predicted_at_least_16k_and_zero_actual_hits": predicted_hits_but_zero_actual,
            "weighted_local_and_external_cache_hit": (local + external) / prompt if prompt else None,
        }

    t0 = formal_routes[0]["route"]["monotonic_ns"]
    finished_early = [
        request for request in formal_routes if "finish" in request
        and request["finish"]["monotonic_ns"] <= t0 + 240 * 10**9
    ]
    report["formal"] = aggregate(formal_routes)
    report["formal_by_rank"] = {
        rank: aggregate([request for request in formal_routes if request["route"]["rank"] == rank])
        for rank in range(4)
    }
    report["formal_route_sources"] = Counter(
        request["route"]["route_source"] for request in formal_routes
    )
    report["finished_within_240_s_from_first_formal_router_dispatch"] = aggregate(finished_early)
    return report


def compare_sessions(control_path, candidate_path):
    def index(path):
        by_turn = {}
        for row in c64_rows(path):
            if not row["measured"]:
                continue
            key = row["session"], row["turn"], row["tag"]
            if key in by_turn:
                raise ValueError("Duplicate benchmark session turn")
            by_turn[key] = row
        return by_turn

    control, candidate = map(index, (control_path, candidate_path))
    common = control.keys() & candidate.keys()
    report = {
        "common_session_turns": len(common), "control_only": len(control.keys() - common),
        "candidate_only": len(candidate.keys() - common), "by_tag": {},
    }
    for tag in ("agentx-main", "agentx-sub"):
        rows = [
            (control[key], candidate[key]) for key in common if key[2] == tag
            and succeeded(control[key]) and succeeded(candidate[key])
        ]
        decode_pairs = [
            (a, b) for a, b in rows if a["out_tokens"] >= 512
            and all(a[field] == b[field] for field in ("in_tokens", "cached_tokens", "out_tokens"))
            and a["last_token_s"] > a["ttft"] and b["last_token_s"] > b["ttft"]
        ]

        def p95(values):
            values = list(values)
            return statistics.quantiles(values, n=20, method="inclusive")[18] if len(values) > 1 else (
                values[0] if values else None
            )

        def decode_rate(row):
            return (row["out_tokens"] - 1) / (row["last_token_s"] - row["ttft"])

        report["by_tag"][tag] = {
            "successful_pairs": len(rows),
            "output_length_matches": sum(a["out_tokens"] == b["out_tokens"] for a, b in rows),
            "ttft_p95_s": [p95(r[i]["ttft"] for r in rows) for i in (0, 1)],
            "e2e_p95_s": [p95(r[i]["e2e"] for r in rows) for i in (0, 1)],
            "matched_input_cache_output_decode_pairs": len(decode_pairs),
            "decode_rate_median_tok_s": [
                statistics.median(decode_rate(pair[i]) for pair in decode_pairs)
                if decode_pairs else None for i in (0, 1)
            ],
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--candidate-route-start", type=int,
                        help="Zero-based route index for the first C64 request")
    args = parser.parse_args()
    if args.candidate_route_start is not None and args.candidate_route_start < 0:
        parser.error("--candidate-route-start must be nonnegative")
    history_ledger = HISTORICAL / "c64-final-requests.jsonl"
    historical = summarize(HISTORICAL / "c64-final-result.json", history_ledger)
    report = {"historical": historical, "historical_router_events": summarize_router_events(
        HISTORICAL.parent, history_ledger
    )}
    if args.candidate:
        candidate = summarize(args.candidate / "result.json", args.candidate / "requests.jsonl")
        report["candidate"] = candidate
        report["paired_session_turns_control_then_candidate"] = compare_sessions(
            history_ledger, args.candidate / "requests.jsonl"
        )
        report["candidate_router_events"] = summarize_router_events(
            args.candidate.parent, args.candidate / "requests.jsonl", args.candidate_route_start
        )
        report["same_workload"] = all(historical[key] == candidate[key] for key in (
            "contract", "continuous_usage", "parameters",
        ))
        report["c64_workload_parameters_match"] = (
            all(historical["contract"][key] == candidate["contract"][key]
                for key in CONTRACT_FIELDS if key != "parameters_sha256")
            and historical["continuous_usage"] == candidate["continuous_usage"]
            and {key: value for key, value in historical["benchmark_parameters"].items()
                 if key != "concurrency"}
            == {key: value for key, value in candidate["benchmark_parameters"].items()
                if key != "concurrency"}
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
