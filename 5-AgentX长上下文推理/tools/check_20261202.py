#!/usr/bin/env python3
"""Check the December 2 archive and saved numerical records using only CPU files."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/20261202"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def load(path):
    return json.loads(path.read_text())

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()

def manifest(name):
    rows = load(DOC / name)
    seen = set()
    for row in rows:
        relative = row["path"]
        parts = PurePosixPath(relative)
        require(relative and not parts.is_absolute() and ".." not in parts.parts,
                "Invalid archive path: " + relative)
        require(relative not in seen, "Duplicate archive path: " + relative)
        seen.add(relative)
        path = ROOT / relative
        require(not path.is_symlink() and path.is_file() and
                path.resolve().is_relative_to(ROOT), "Missing archive file: " + relative)
        require(path.stat().st_size == row["bytes"] and digest(path) == row["sha256"],
                "Archive content changed: " + relative)
    require(bool(seen), "Empty archive manifest")
    return seen

def check_failed_runs():
    jobs = {"native": "f6fc6c19b0f945ad8d189a9dfdf23f2d",
            "nosplit": "77f2aaa74a4441d7ad69fc7f27f757b2"}
    for name, job in jobs.items():
        directory = ROOT / f"results/agentx-2000-{name}4567-20261202-01/agentx-c64-01"
        status = load(directory / "terminal-or-latest-status.json")
        require(status["id"] == job and status["status"] == "failed", "Failed job identity changed")
        require(status["progress"]["phase"] == "warmup" and
                status["progress"]["points_completed"] == 0, "Unexpected measured window")
        spec = status["spec"]
        require(spec["profile"] == "agentx-256k-v1" and spec["concurrency"] == [64]
                and spec["duration_s"] == 1200 and spec["seed"] == 42,
                "Benchmark contract changed")
        require((directory / "requests.jsonl").stat().st_size == 0,
                "Unexpected formal request rows")
        collected = load(directory / "collection-status.json")
        require(collected["status"] == "failed" and not collected["complete"]
                and "result.json" in {x["name"] for x in collected["missing"]},
                "Missing-artifact record changed")
        log = (directory / "runner.log").read_text()
        require(("stream_error" if name == "native" else "request_error") in log,
                "Expected warmup error missing")
    return len(jobs)

def check_long_outputs():
    directory = ROOT / "results/agentx-2000-nosplit4567-20261202-01/long-output1024"
    def records(name):
        return [json.loads(line) for line in (directory / name).read_text().splitlines()]
    serial, parallel = records("serial.jsonl"), records("requests.jsonl")
    require(len(serial) == len(parallel) == 4, "Expected four long output cases")
    for rank, (a, b, length) in enumerate(zip(serial, parallel, [4097, 4100, 65536, 131072])):
        require(a["rank"] == b["rank"] == rank and a["label"] == b["label"]
                and a["prompt_sha256"] == b["prompt_sha256"] and a["ok"] and b["ok"],
                "Long output identity mismatch")
        require(len(a["output_ids"]) == len(b["output_ids"]) == 1024
                and a["output_ids"] == b["output_ids"], "Long output IDs differ")
        for row in (a, b):
            usage = row["result"]["usage"]
            require(usage["prompt_tokens"] == length and usage["completion_tokens"] == 1024
                    and usage["prompt_tokens_details"]["cached_tokens"] == 0,
                    "Long output token contract changed")
    summary = load(directory / "summary.json")
    require(summary["passed"] and summary["independent_serial_vs_parallel"]
            and all(x["ok"] and x["full1024_equal"] for x in summary["checks"]),
            "Long output summary changed")
    return 4096

def check_operator():
    summary = load(ROOT / "results/packetnosplit4567-operator-20261202-01/summary.json")
    require(summary["status"] == "four_rank_two_private_lane_operator_gate_passed"
            and summary["physical_gpus"] == [4, 5, 6, 7], "Operator gate identity changed")
    require(not summary["full_model_qualified"] and summary["formal_score"] is None,
            "Operator evidence was promoted beyond its scope")
    ranks = summary["records_by_rank"]
    require(len(ranks) == 4 and {r["rank"] for r in ranks} == {0, 1, 2, 3}
            and all(r["passed"] and len(r["cases"]) == 26 for r in ranks),
            "Operator case coverage changed")
    metrics = 0
    def visit(value):
        nonlocal metrics
        if isinstance(value, dict):
            if {"finite", "relative_l2", "cosine"} <= value.keys():
                require(value["finite"] and math.isfinite(value["relative_l2"])
                        and math.isfinite(value["cosine"]) and value["relative_l2"] <= 0.03
                        and value["cosine"] >= 0.999, "Saved operator metric failed")
                metrics += 1
            for item in value.values(): visit(item)
        elif isinstance(value, list):
            for item in value: visit(item)
    visit(ranks)
    require(metrics > 0, "No operator metrics")
    return metrics

def main():
    sources = manifest("SOURCE-MANIFEST.json")
    archive = manifest("ARCHIVE-MANIFEST.json")
    require(sources <= archive, "Archive manifest omits source files")
    print(json.dumps({"passed": True, "source_files": len(sources), "archive_files": len(archive),
                      "failed_warmup_jobs": check_failed_runs(),
                      "exact_long_output_tokens": check_long_outputs(),
                      "operator_metrics": check_operator(),
                      "GPU_used": False, "network_used": False}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
