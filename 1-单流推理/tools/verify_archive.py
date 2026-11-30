#!/usr/bin/env python3
"""Verify archived bytes and independently recompute six C1 anchor rounds.

Standard library only; no model, service, GPU, torch or vLLM access. Provenance
selects the six original files, but its aggregate/round score labels are never
used as measurement inputs. This verifies an archive, not a new GPU rerun.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import sys
import zlib


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, label, *, positive=False):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value), f"{label}: finite number required")
    require(not positive or value > 0, f"{label}: positive number required")
    return float(value)


def integer(value, label, expected=None):
    require(type(value) is int, f"{label}: integer required")
    require(expected is None or value == expected, f"{label}: expected {expected}, got {value}")
    return value


def same(actual, expected, label):
    require(math.isclose(number(actual, label), expected, rel_tol=1e-9, abs_tol=1e-7),
            f"{label}: expected recomputed {expected}, got {actual}")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_file(root, relative):
    require(isinstance(relative, str) and relative and "\\" not in relative
            and "\0" not in relative, "manifest path must be a nonempty POSIX relative path")
    p = PurePosixPath(relative)
    require(not p.is_absolute() and ".." not in p.parts and ":" not in p.parts[0],
            f"manifest path escape: {relative}")
    require(relative == p.as_posix(), f"manifest path is not canonical: {relative}")
    actual = (root / relative).resolve(strict=True)
    require(root in actual.parents and actual.is_file(), f"manifest target escaped or is not a file: {relative}")
    return actual


def verify_manifest(root):
    manifest = root / "SOURCE-MANIFEST.json"
    require(manifest.is_file(), "missing SOURCE-MANIFEST.json")
    raw = json.loads(manifest.read_text())
    if isinstance(raw, dict):
        require(("files" in raw) != ("entries" in raw), "manifest requires exactly one of files or entries")
        rows = raw.get("files", raw.get("entries"))
    else:
        rows = raw
    require(isinstance(rows, list) and rows, "manifest must contain a nonempty entry list")
    by_name, by_source, resolved = {}, {}, set()
    total_bytes = 0
    for row in rows:
        require(isinstance(row, dict), "manifest entry must be an object")
        for key in ("path", "source", "sha256", "bytes", "role"):
            require(key in row, f"manifest entry missing {key}")
        relative = row["path"]
        require(relative not in by_name, f"duplicate manifest path: {relative}")
        path = safe_file(root, relative)
        require(path not in resolved, f"duplicate resolved manifest target: {relative}")
        expected = row["sha256"]
        require(isinstance(expected, str) and len(expected) == 64
                and all(c in "0123456789abcdef" for c in expected), f"invalid SHA256: {relative}")
        size = integer(row["bytes"], f"manifest bytes {relative}")
        require(size >= 0 and path.stat().st_size == size, f"size mismatch: {relative}")
        require(digest(path) == expected, f"SHA256 mismatch: {relative}")
        require(isinstance(row["source"], str) and row["source"], f"invalid source: {relative}")
        require(isinstance(row["role"], str) and row["role"], f"invalid role: {relative}")
        item = {**row, "local_file": path}
        by_name[relative] = item
        by_source.setdefault(row["source"], []).append(item)
        resolved.add(path)
        total_bytes += size
    return by_name, by_source, {"entries": len(rows), "bytes": total_bytes,
                               "manifest_sha256": digest(manifest), "all_hashes_verified": True}


def selected_rounds(root, by_name, by_source):
    provenance_path = root / "provenance.json"
    require(provenance_path.is_file(), "missing provenance.json")
    provenance = json.loads(provenance_path.read_text())
    require(isinstance(provenance, dict), "provenance must be an object")
    rounds = provenance.get("rounds")
    require(isinstance(rounds, list) and len(rounds) == 6, "provenance must select exactly six raw rounds")
    chosen, seen = [], set()
    for row in rounds:
        if isinstance(row, str):
            original = row
        else:
            require(isinstance(row, dict), "round provenance must be source string or object")
            original = row.get("file", row.get("source", row.get("path")))
        require(isinstance(original, str) and original, "round source filename missing")
        matches = by_source.get(original, [])
        if not matches and original in by_name:
            matches = [by_name[original]]
        require(len(matches) == 1, f"raw round must map uniquely through manifest source/path: {original}")
        item = matches[0]
        require(item["path"].endswith(".json.gz"), f"raw round must be gzip JSON: {item['path']}")
        require(item["path"] not in seen, f"duplicate raw round selection: {item['path']}")
        if isinstance(row, dict) and "sha256" in row:
            require(row["sha256"] == item["sha256"], f"round provenance/manifest hash conflict: {original}")
        chosen.append(item)
        seen.add(item["path"])
    return chosen, digest(provenance_path)


def cache_evidence(doc, label):
    delta = doc["server_delta"]
    require(delta.get("available") is True, f"{label}: unavailable server metric delta")
    before = doc["server_before"]["counters"]
    after = doc["server_after"]["counters"]
    hits = number(after["prefix_hits"], label + " prefix_hits after") - number(before["prefix_hits"], label + " prefix_hits before")
    queries = number(after["prefix_queries"], label + " prefix_queries after") - number(before["prefix_queries"], label + " prefix_queries before")
    require(hits == 0 and queries > 0, f"{label}: expected independently observed zero hits and positive queries")
    same(delta["counters"]["prefix_hits"], hits, label + " prefix hit delta")
    same(delta["counters"]["prefix_queries"], queries, label + " prefix query delta")
    cached = doc["cache"]
    require(cached.get("verified") is True and cached.get("errors") == [], f"{label}: cache validation failed")
    same(cached["hit_ratio"], 0, label + " cache hit ratio")
    return {"prefix_hits_delta": hits, "prefix_queries_delta": queries, "hit_ratio": 0.0}


def recompute_round(item):
    label = item["path"]
    with gzip.open(item["local_file"], "rt", encoding="utf-8") as stream:
        doc = json.load(stream)
    require(isinstance(doc, dict), f"{label}: raw document must be an object")
    require(doc.get("status") == "completed" and doc.get("phase") == "formal", f"{label}: not a completed formal round")
    require(doc.get("reason") == [] and doc.get("measurement_valid") is True
            and doc.get("sample_sufficient") is True, f"{label}: invalid/insufficient measurement")
    round_no = integer(doc["round"], label + " round")
    condition = doc["condition"]
    for k, expected in (("isl_tokens", 169), ("osl_tokens", 512), ("concurrency", 1)):
        integer(condition[k], label + " condition " + k, expected)
    require(condition.get("content") == "code" and condition.get("cache_state") == "cold", f"{label}: wrong content/cache workload")
    require(condition.get("arrival") == {"mode": "closed-loop", "rate": None}, f"{label}: wrong arrival mode")
    raw, summary = doc["raw"], doc["summary"]
    integer(raw["concurrency"], label + " raw concurrency", 1)
    integer(raw["max_inflight"], label + " max_inflight", 1)
    requests = raw["requests"]
    require(isinstance(requests, list) and len(requests) == 20, f"{label}: expected exactly20 raw requests")
    for key in ("offered", "admitted", "completed"):
        integer(raw[key], label + " raw " + key, 20)
    integer(raw["client_dropped"], label + " dropped", 0)
    output_tokens, input_tokens, ttfts, legacy_tpots, last_tpots = 0, 0, [], [], []
    ids, intervals = set(), []
    start = number(raw["started_monotonic"], label + " started")
    end = number(raw["ended_monotonic"], label + " ended")
    wall = number(raw["wall_duration_s"], label + " wall", positive=True)
    same(end - start, wall, label + " raw monotonic wall")
    for i, req in enumerate(requests):
        rlabel = f"{label} request{i}"
        require(isinstance(req, dict), rlabel + ": object required")
        require(req.get("success") is True and req.get("request_ok") is True
                and req.get("measurement_valid") is True and req.get("http_ok") is True
                and req.get("stream_complete") is True and req.get("status_code") == 200
                and req.get("finish_reason") and not req.get("error"), rlabel + ": failed/incomplete request")
        request_id = req.get("request_id")
        require(isinstance(request_id, str) and request_id not in ids, rlabel + ": missing/duplicate request ID")
        ids.add(request_id)
        inp = integer(req["prompt_tokens"], rlabel + " actual prompt tokens", 169)
        out = integer(req["completion_tokens"], rlabel + " actual output tokens", 512)
        t0, first, last, done = (number(req[k], rlabel + " " + k) for k in ("t0", "t_first", "t_last", "t_end"))
        require(start - 1e-6 <= t0 <= first <= last <= done <= end + 1e-6, rlabel + ": timing order/outside round")
        intervals.append((t0, done))
        input_tokens += inp
        output_tokens += out
        ttfts.append(1000 * (first - t0))
        legacy_tpots.append(1000 * (done - first) / (out - 1))
        last_tpots.append(1000 * (last - first) / (out - 1))
    ordered = sorted(intervals)
    require(all(a[1] <= b[0] + 1e-9 for a, b in zip(ordered, ordered[1:])),
            label + ": raw request intervals overlap; not C1")
    tps = output_tokens / wall
    for key, expected in (("successful", 20), ("completed", 20), ("output_tokens", output_tokens), ("input_tokens", input_tokens), ("max_inflight", 1)):
        integer(summary[key], label + " summary " + key, expected)
    same(summary["output_tps"], tps, label + " summary output_tps")
    same(summary["wall_duration_s"], wall, label + " summary wall")
    cached = cache_evidence(doc, label)
    return {"round": round_no, "path": label, "sha256": item["sha256"],
            "requests": 20, "failures": 0, "actual_input_tokens_each": 169,
            "actual_output_tokens_each": 512, "output_tokens": output_tokens,
            "wall_duration_s": wall, "output_tps": tps, "ttft_mean_ms": statistics.mean(ttfts),
            "ttft_median_ms": statistics.median(ttfts), "legacy_tpot_mean_ms": statistics.mean(legacy_tpots),
            "legacy_decode_tps": 1000 / statistics.mean(legacy_tpots),
            "last_output_conventional_tpot_mean_ms": statistics.mean(last_tpots),
            "first_chunk_exact_requests": sum(r.get("first_chunk_tokens_exact") is True for r in requests),
            "cache": cached}


def verify(bundle_root):
    root = Path(bundle_root).expanduser().resolve(strict=True)
    require(root.is_dir(), "bundle root must be a directory")
    by_name, by_source, manifest = verify_manifest(root)
    chosen, provenance_sha = selected_rounds(root, by_name, by_source)
    rounds = sorted((recompute_round(item) for item in chosen), key=lambda x: x["round"])
    require([r["round"] for r in rounds] == list(range(1, 7)), "raw round numbers must be exactly1..6")
    scores = [r["output_tps"] for r in rounds]
    mean = statistics.mean(scores)
    legacy = statistics.mean(r["legacy_tpot_mean_ms"] for r in rounds)
    return {"passed": True, "scope": "archived bytes and raw-request arithmetic; not GPU rerun qualification",
            "manifest": manifest, "provenance_sha256": provenance_sha, "rounds": rounds,
            "aggregate": {"rounds": 6, "successful_requests": 120, "failures": 0,
                          "output_tps_mean": mean, "output_tps_median": statistics.median(scores),
                          "output_tps_sample_stdev": statistics.stdev(scores),
                          "output_tps_sample_cv_pct": 100 * statistics.stdev(scores) / mean,
                          "ttft_mean_ms": statistics.mean(r["ttft_mean_ms"] for r in rounds),
                          "legacy_tpot_mean_ms": legacy, "legacy_decode_tps": 1000 / legacy,
                          "legacy_decode_note": "(completion_tokens-1)/(t_end-t_first), reciprocal of mean TPOT; first SSE chunk token count may be inexact",
                          "output_tps_formula": "sum(successful raw.request completion_tokens)/raw.wall_duration_s"},
            "torch_imported": False, "GPU_initialized": False, "service_accessed": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(verify(args.bundle_root), indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, EOFError, zlib.error) as exc:
        print(json.dumps({"passed": False, "error": str(exc)}, allow_nan=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
