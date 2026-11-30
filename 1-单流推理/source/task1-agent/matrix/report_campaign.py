#!/usr/bin/env python3
"""Read an existing matrix campaign and write a separate, immutable report.

Only the selected source directory is read. Artifacts are loaded one at a time;
large request/output/event arrays are discarded after extracting each attempt.
No HTTP, GPU, tokenizer or matrix runner imports are used.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


FORMAL = re.compile(r"formal-(\d+)-(.+)\.json(?:\.gz)?$")
CASE_ID = re.compile(r"[0-9a-f]{24}$")
STATUSES = {"completed", "failed", "insufficient", "blocked", "interrupted", "running"}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def reject_constant(value):
    raise ValueError("nonfinite JSON: " + value)


def finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("nonfinite JSON: " + value)
    return parsed


def safe_path(root, path):
    path = Path(path)
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError("path escapes the selected campaign: " + str(path))
    return resolved


def load_json(root, path, optional=False):
    path = safe_path(root, path)
    if optional and not path.exists():
        return None
    with (gzip.open(path, "rt", encoding="utf-8") if path.name.endswith(".gz")
          else path.open(encoding="utf-8")) as f:
        value = json.load(f, parse_constant=reject_constant, parse_float=finite_float)
    return value


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    at = (len(ordered) - 1) * fraction
    lower, upper = math.floor(at), math.ceil(at)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (at - lower)


def distribution(values):
    vals = [x for x in values if number(x)]
    return {"count": len(vals), "mean": statistics.mean(vals) if vals else None,
            "min": min(vals) if vals else None, "max": max(vals) if vals else None,
            "p50": percentile(vals, .5), "p99": percentile(vals, .99)}


def token_stats(requests, key):
    vals = [r[key] for r in requests if count(r.get(key))]
    return {"observed": len(vals), "missing": len(requests) - len(vals),
            "sum": sum(vals), "min": min(vals) if vals else None,
            "max": max(vals) if vals else None,
            "mean": sum(vals) / len(vals) if vals else None}


def merge_tokens(rows, key):
    vals = [r["tokens"][key] for r in rows]
    n = sum(v["observed"] for v in vals)
    total = sum(v["sum"] for v in vals)
    return {"observed": n, "missing": sum(v["missing"] for v in vals), "sum": total,
            "min": min((v["min"] for v in vals if v["min"] is not None), default=None),
            "max": max((v["max"] for v in vals if v["max"] is not None), default=None),
            "mean": total / n if n else None}


def attempt_evidence(root, path, value, case, identity, baseline_repeats):
    """Validate identity and derive a compact attempt record from raw requests."""
    relative = str(path.relative_to(root))
    match = FORMAL.fullmatch(path.name)
    if not match:
        raise ValueError("unexpected formal artifact filename")
    ordinal = int(match[1])
    if ordinal < 1 or not isinstance(value, dict):
        raise ValueError("invalid formal artifact")
    expected = {"identity": identity, "case_id": case["id"], "phase": "formal", "round": ordinal}
    if any(value.get(k) != v for k, v in expected.items()):
        raise ValueError("identity/case/phase/round mismatch")
    if value.get("attempt") is not None and value["attempt"] != match[2]:
        raise ValueError("filename and attempt id mismatch")
    if value.get("condition") is not None and value["condition"] != case["condition"]:
        raise ValueError("artifact condition differs from plan")
    status = value.get("status")
    if status not in STATUSES:
        raise ValueError("unknown attempt status")
    summary = value.get("summary") or {}
    raw = value.get("raw") or {}
    if not isinstance(summary, dict) or not isinstance(raw, dict):
        raise ValueError("invalid summary/raw structure")
    requests = raw.get("requests", [])
    if not isinstance(requests, list) or any(not isinstance(r, dict) for r in requests):
        raise ValueError("invalid request list")
    successful = [r for r in requests if r.get("success")]
    issues = []
    if status == "completed" and not requests:
        issues.append("completed_without_raw_requests")
    for r in successful:
        if not count(r.get("prompt_tokens")) or not count(r.get("completion_tokens")) or r.get("completion_tokens", 0) <= 0:
            issues.append("successful_request_missing_token_usage")
    if status == "completed" and len(successful) != len(requests):
        issues.append("completed_with_unsuccessful_requests")
    wall = raw.get("wall_duration_s")
    known_success_tokens = all(count(r.get("completion_tokens")) for r in successful)
    window = (sum(r["completion_tokens"] for r in successful) / wall
              if successful and known_success_tokens and number(wall) and wall > 0 else None)
    if status == "completed" and window is None:
        issues.append("completed_without_recomputable_window_throughput")
    reported_window = summary.get("output_tps")
    if number(window) and number(reported_window) and not math.isclose(window, reported_window, rel_tol=1e-8, abs_tol=1e-8):
        issues.append("output_tps_disagrees_with_raw_tokens_and_wall")
    ttft = [r.get("ttft_ms") for r in successful if number(r.get("ttft_ms"))]
    legacy = []
    for r in successful:
        n, first, end = r.get("completion_tokens"), r.get("t_first"), r.get("t_end")
        if count(n) and n > 1 and number(first) and number(end) and end > first:
            legacy.append(1000 * (end - first) / (n - 1))
    if status == "completed" and len(ttft) != len(successful):
        issues.append("incomplete_ttft_evidence")
    delta = value.get("server_delta") or {}
    counters = delta.get("counters") or {}
    accepted, drafted = counters.get("accepted_tokens"), counters.get("draft_tokens")
    hits, queries = counters.get("prefix_hits"), counters.get("prefix_queries")
    gpu = value.get("gpu") or {}
    samples = value.get("server_samples") or []
    monitoring = {"gpu_available": gpu.get("available"), "gpu_complete": gpu.get("complete"),
                  "gpu_errors": gpu.get("errors", []), "gpu_power_w": gpu.get("total_power_w"),
                  "gpu_per_device": gpu.get("per_gpu", {}),
                  "server_sample_count": len(samples),
                  "server_samples_unavailable": sum(not s.get("available") for s in samples),
                  "server_samples_with_errors": sum(bool(s.get("errors")) for s in samples),
                  "server_delta_available": delta.get("available"),
                  "server_delta_errors": delta.get("errors", [])}
    group = "first_pass" if ordinal == 1 else "initial_replication" if ordinal <= baseline_repeats else "additional_replication"
    return {
        "file": relative, "case_id": case["id"], "round": ordinal,
        "attempt": value.get("attempt", match[2]), "phase": "formal", "group": group,
        "status": status, "reason": value.get("reason", []),
        "quality_limitations": value.get("quality_limitations", []),
        "verification_issues": sorted(set(issues)),
        "performance_eligible": status == "completed" and not issues,
        "measurement_valid": value.get("measurement_valid"),
        "sample_sufficient": value.get("sample_sufficient"),
        "window_tps": window, "reported_window_tps": reported_window,
        "legacy_tpot_mean_ms": statistics.mean(legacy) if legacy else None,
        "legacy_decode_tps": 1000 / statistics.mean(legacy) if legacy else None,
        "ttft_p99_ms": percentile(ttft, .99), "ttft_sample_count": len(ttft),
        "p99_sample_warning": len(ttft) < 100,
        "tokens": {"prompt_tokens": token_stats(requests, "prompt_tokens"),
                   "completion_tokens": token_stats(requests, "completion_tokens")},
        "requests": {"raw_count": len(requests), "successful": len(successful),
                     "offered": raw.get("offered"), "admitted": raw.get("admitted"),
                     "client_dropped": raw.get("client_dropped"),
                     "transport_or_measurement_failed": len(requests) - len(successful),
                     "timeout_pct": summary.get("timeout_pct"),
                     "finish_reasons": dict(Counter(str(r.get("finish_reason")) for r in requests))},
        "timing": {"admission_s": raw.get("admission_duration_s"), "drain_s": raw.get("drain_duration_s"),
                   "wall_s": wall, "termination_reason": raw.get("termination_reason")},
        "accepted_tokens_delta": accepted, "draft_tokens_delta": drafted,
        "acceptance_ratio": accepted / drafted if number(accepted) and number(drafted) and drafted > 0 else None,
        "prefix_hits_delta": hits, "prefix_queries_delta": queries,
        "prefix_hit_ratio": hits / queries if number(hits) and number(queries) and queries > 0 else None,
        "monitoring": monitoring,
    }


def aggregate(rows):
    eligible = [r for r in rows if r["performance_eligible"]]
    windows = [r["window_tps"] for r in eligible if number(r["window_tps"])]
    tpots = [r["legacy_tpot_mean_ms"] for r in eligible if number(r["legacy_tpot_mean_ms"]) and r["legacy_tpot_mean_ms"] > 0]
    ttft = [r["ttft_p99_ms"] for r in eligible if number(r["ttft_p99_ms"])]
    mean = statistics.mean(windows) if windows else None
    cv = statistics.stdev(windows) / mean * 100 if len(windows) >= 2 and mean else None
    def counter_total(key):
        vals = [r.get(key) for r in rows]
        return {"value": sum(vals) if vals and all(number(v) for v in vals) else None,
                "observed": sum(number(v) for v in vals), "expected": len(vals)}
    accepted = counter_total("accepted_tokens_delta")
    drafted = counter_total("draft_tokens_delta")
    return {
        "attempt_or_round_count": len(rows), "status_counts": dict(Counter(r["status"] for r in rows)),
        "performance_eligible_count": len(eligible),
        "performance_scope": "only eligible completed entries; all status/attempt counts remain above",
        "window_tps_mean": mean, "window_tps_median": statistics.median(windows) if windows else None,
        "window_sample_cv_pct": cv,
        "legacy_tpot_round_mean_ms": statistics.mean(tpots) if tpots else None,
        "legacy_decode_from_mean_round_tpot_tps": 1000 / statistics.mean(tpots) if tpots else None,
        "ttft_round_p99_mean_ms": statistics.mean(ttft) if ttft else None,
        "ttft_round_p99_median_ms": statistics.median(ttft) if ttft else None,
        "eligible_rounds_with_under_100_ttft_samples": sum(r["p99_sample_warning"] for r in eligible),
        "all_entry_tokens": {key: merge_tokens(rows, key) for key in ("prompt_tokens", "completion_tokens")},
        "eligible_entry_tokens": {key: merge_tokens(eligible, key) for key in ("prompt_tokens", "completion_tokens")},
        "accepted_tokens_delta": accepted, "draft_tokens_delta": drafted,
        "acceptance_ratio": accepted["value"] / drafted["value"]
                            if accepted["value"] is not None and drafted["value"] else None,
        "prefix_hits_delta": counter_total("prefix_hits_delta"),
        "prefix_queries_delta": counter_total("prefix_queries_delta"),
        "monitoring": {
            "gpu_unavailable_entries": sum(r["monitoring"]["gpu_available"] is not True for r in rows),
            "gpu_incomplete_entries": sum(r["monitoring"]["gpu_complete"] is not True for r in rows),
            "gpu_error_count": sum(len(r["monitoring"]["gpu_errors"]) for r in rows),
            "server_unavailable_samples": sum(r["monitoring"]["server_samples_unavailable"] for r in rows),
            "server_samples_with_errors": sum(r["monitoring"]["server_samples_with_errors"] for r in rows),
            "delta_unavailable_entries": sum(r["monitoring"]["server_delta_available"] is not True for r in rows),
        },
    }


def _fmt(value):
    return "—" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)


def build_report(source, destination):
    root = Path(source).resolve()
    dest = Path(destination).resolve()
    if not root.is_dir():
        raise ValueError("campaign directory does not exist")
    if dest == root or dest.is_relative_to(root) or root.is_relative_to(dest):
        raise ValueError("report destination must be separate from the source campaign tree")
    if dest.exists():
        raise ValueError("report destination already exists; use a new directory")
    meta = load_json(root, root / "run.json")
    config = load_json(root, root / "config.json")
    progress = load_json(root, root / "progress.json", optional=True) or {}
    targets = load_json(root, root / "repeat_targets.json", optional=True) or {}
    identity = meta.get("identity")
    if not isinstance(identity, str) or not identity:
        raise ValueError("campaign identity is missing")
    baseline_repeats = config.get("measurement", {}).get("repeats")
    if not count(baseline_repeats) or baseline_repeats < 1:
        raise ValueError("invalid baseline repeat target")
    plan = []
    seen = set()
    with safe_path(root, root / "plan.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            case = json.loads(line)
            cid = case.get("id")
            if not isinstance(cid, str) or not CASE_ID.fullmatch(cid) or cid in seen:
                raise ValueError("invalid or duplicate plan case id")
            if hashlib.sha256(canonical(case["condition"]).encode()).hexdigest()[:24] != cid:
                raise ValueError("plan condition hash does not match case id")
            seen.add(cid)
            plan.append(case)
    dest.mkdir(parents=True)
    counts = Counter(theoretical=len(plan))
    rejection_count = 0
    historical_statuses = Counter()
    latest_statuses = Counter()
    first_statuses = Counter()
    group_statuses = {k: Counter() for k in ("first_pass", "initial_replication", "additional_replication")}
    anchor_cases = []
    markdown = ["# Matrix campaign evidence report", "", f"Source: `{root}`", f"Identity: `{identity}`", "",
                "Performance columns use eligible latest formal rounds. Historical failures, insufficient attempts and rejected evidence remain separately accounted.", "",
                "| Case | Latest target rounds | Eligible | Historical non-completed attempts | Window mean / median | Sample CV % | Legacy decode | TTFT p99 mean / median ms |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
    with (dest / "attempts.jsonl").open("x", encoding="utf-8") as attempts_out, \
         (dest / "cases.jsonl").open("x", encoding="utf-8") as cases_out, \
         (dest / "rejected_artifacts.jsonl").open("x", encoding="utf-8") as rejected_out:
        def reject(path, reason):
            nonlocal rejection_count
            rejection_count += 1
            rejected_out.write(canonical({"file": str(path), "reason": reason}) + "\n")

        for case in plan:
            cid = case["id"]
            if case.get("status") == "excluded":
                counts["excluded"] += 1
                cases_out.write(canonical({"case_id": cid, "condition": case["condition"], "status": "excluded",
                                           "reason": case.get("reason", [])}) + "\n")
                continue
            counts["planned"] += 1
            target = targets.get(cid, baseline_repeats)
            if not count(target) or target < baseline_repeats:
                raise ValueError("invalid repeat target for " + cid)
            counts["target_rounds"] += target
            by_file = {}
            case_path = root / "cases" / cid
            try:
                safe_path(root, case_path)
                paths = sorted(p for p in case_path.iterdir() if FORMAL.fullmatch(p.name)) if case_path.is_dir() else []
            except (ValueError, OSError) as exc:
                reject(case_path, str(exc))
                paths = []
            for path in paths:
                try:
                    resolved = safe_path(root, path)
                    if resolved.parent != case_path.resolve() or not resolved.is_file():
                        raise ValueError("artifact does not belong directly to its case directory")
                    before = resolved.stat()
                    value = load_json(root, path)
                    compact = attempt_evidence(root, path, value, case, identity, baseline_repeats)
                    del value
                    after = resolved.stat()
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise ValueError("artifact changed while being read")
                    if compact["round"] > target:
                        raise ValueError("artifact round exceeds recorded target")
                    compact["artifact_size_bytes"] = before.st_size
                    checksum = hashlib.sha256()
                    with resolved.open("rb") as raw_file:
                        for block in iter(lambda: raw_file.read(1024 * 1024), b""):
                            checksum.update(block)
                    compact["artifact_sha256"] = checksum.hexdigest()
                    by_file[compact["file"]] = compact
                except (OSError, EOFError, ValueError, TypeError, KeyError, OverflowError) as exc:
                    reject(path.relative_to(root), type(exc).__name__ + ": " + str(exc))
            state = progress.get(cid, {})
            latest = []
            missing = []
            for n in range(1, target + 1):
                item = state.get("rounds", {}).get(f"formal-{n:03d}", {})
                filename = item.get("file")
                selected = by_file.get(filename)
                if selected is None or selected["round"] != n:
                    missing.append(n)
                    if filename:
                        reject(filename, "progress latest artifact is missing or invalid for this round")
                    continue
                if item.get("status") != selected["status"]:
                    reject(filename, "progress status disagrees with artifact status")
                    missing.append(n)
                    continue
                latest.append(selected)
            latest_files = {r["file"] for r in latest}
            rows = list(by_file.values())
            for row in rows:
                row["selected_latest"] = row["file"] in latest_files
                attempts_out.write(canonical(row) + "\n")
                historical_statuses[row["status"]] += 1
                group_statuses[row["group"]][row["status"]] += 1
            for row in latest:
                latest_statuses[row["status"]] += 1
                if row["round"] == 1:
                    first_statuses[row["status"]] += 1
            counts["missing_latest_rounds"] += len(missing)
            latest_summary = aggregate(latest)
            historical = aggregate(rows)
            complete = not missing and all(r["performance_eligible"] for r in latest) and len(latest) == target
            stable = complete and len(latest) >= 3 and latest_summary["window_sample_cv_pct"] is not None and latest_summary["window_sample_cv_pct"] <= 5
            counts["latest_complete_cases"] += complete
            counts["latest_repeat_stable_cases"] += stable
            item = {"case_id": cid, "condition": case["condition"], "target_rounds": target,
                    "progress_status": state.get("status", "pending"), "missing_latest_rounds": missing,
                    "latest_complete": complete, "latest_repeat_stable": stable,
                    "latest_formal": latest_summary, "all_attempts": historical,
                    "first_pass_latest": aggregate([r for r in latest if r["round"] == 1]),
                    "initial_replication_latest": aggregate([r for r in latest if 1 < r["round"] <= baseline_repeats]),
                    "additional_replication_latest": aggregate([r for r in latest if r["round"] > baseline_repeats]),
                    "latest_files": sorted(latest_files),
                    "historical_noncompleted_files": [r["file"] for r in rows if r["status"] != "completed"]}
            cases_out.write(canonical(item) + "\n")
            noncompleted = sum(r["status"] != "completed" for r in rows)
            s = latest_summary
            markdown.append(f"| `{cid}` | {len(latest)}/{target} | {s['performance_eligible_count']} | {noncompleted} | {_fmt(s['window_tps_mean'])} / {_fmt(s['window_tps_median'])} | {_fmt(s['window_sample_cv_pct'])} | {_fmt(s['legacy_decode_from_mean_round_tpot_tps'])} | {_fmt(s['ttft_round_p99_mean_ms'])} / {_fmt(s['ttft_round_p99_median_ms'])} |")
            if len(plan) <= 20:
                anchor_cases.append(item)
    summary = {
        "schema_version": 1, "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(root), "identity": identity, "config_sha256": hashlib.sha256(canonical(config).encode()).hexdigest(),
        "coverage": dict(counts), "all_attempt_status_counts": dict(historical_statuses),
        "latest_round_status_counts": dict(latest_statuses), "first_pass_latest_status_counts": dict(first_statuses),
        "all_attempt_group_status_counts": {k: dict(v) for k, v in group_statuses.items()},
        "rejected_artifacts": rejection_count, "small_campaign_cases": anchor_cases,
        "semantics": {
            "latest_selection": "progress.json formal-N pointer; never silently replaced by a successful historical attempt",
            "first_pass": "formal round 1; every retry of that ordinal remains a first-pass attempt",
            "replication": "rounds 2..initial repeats are initial replication; later rounds are explicitly appended replication",
            "window": "successful output usage tokens / raw wall time including drain",
            "legacy_decode": "1000 / arithmetic mean of each eligible round's mean ((request t_end - t_first)*1000/(output_tokens-1))",
            "ttft_p99": "mean/median of round p99 values, not a pooled request p99",
            "cv": "sample stdev of eligible round window TPS / arithmetic mean * 100; null with <2 rounds",
            "tokens": "actual request usage; missing values counted and never estimated",
            "monitoring": "missing/failed GPU and server observations remain explicit; no zero substitution",
            "limits": "CV alone does not establish steady state or saturation. No aggregation across different case conditions.",
        },
    }
    markdown += ["", "## Coverage and attempts", "", "```json", json.dumps({
        "coverage": summary["coverage"], "all_attempt_status_counts": summary["all_attempt_status_counts"],
        "latest_round_status_counts": summary["latest_round_status_counts"],
        "rejected_artifacts": rejection_count}, ensure_ascii=False, indent=2), "```", "",
        "All attempts, including historical failed/insufficient attempts: `attempts.jsonl`. Per-case first-pass/replication and token/cache/monitoring evidence: `cases.jsonl`. Rejected identities and unreadable evidence: `rejected_artifacts.jsonl`.", "",
        "Window throughput includes drain. Legacy decode is the reciprocal of the mean round TPOT, not the mean of request speeds. TTFT values are round p99 summaries; fewer than 100 samples per round are flagged. CV uses sample standard deviation. Missing token/monitoring values remain missing. Stable repetitions do not establish saturation."]
    if anchor_cases:
        markdown += ["", "## Small campaign detail", "", "```json", json.dumps(anchor_cases, ensure_ascii=False, indent=2), "```"]
    (dest / "campaign.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (dest / "campaign.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", help="existing matrix output directory")
    parser.add_argument("--out-report", required=True, help="new directory outside the source campaign tree")
    args = parser.parse_args(argv)
    result = build_report(args.campaign, args.out_report)
    print(json.dumps({"identity": result["identity"], "coverage": result["coverage"],
                      "rejected_artifacts": result["rejected_artifacts"], "report": str(Path(args.out_report).resolve())},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
