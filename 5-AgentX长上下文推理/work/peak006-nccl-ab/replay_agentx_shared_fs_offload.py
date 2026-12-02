"""Measure native KV reuse across DP replicas with pinned replay placement."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import time

from replay_agentx_peak006_mixed import MODEL, NOTE, RANKS, ROOT, ensure_idle, json_write
from replay_swa_branch import BranchReplay


FS_COUNTERS = {
    "read_bytes_total",
    "write_bytes_total",
    "promotion_job_failures_total",
    "cascade_job_failures_total",
    "disk_cached_tokens",
}
FS_METRIC = re.compile(r"^vllm:kv_offload_tiering_([a-z_]+)\{([^{}]*)\}\s+(\S+)$")
CACHE_SOURCE_METRIC = re.compile(
    r"^vllm:prompt_tokens_cached_by_source_total\{([^{}]*)\}\s+(\S+)$"
)
METRIC_LABEL = re.compile(r'([a-z_]+)="([^"\\]*)"')


def fs_counters(lines):
    ranks = {rank: dict.fromkeys(FS_COUNTERS, 0) for rank in RANKS}
    seen = set()
    for line in lines:
        match = FS_METRIC.fullmatch(line)
        if match is not None:
            name, label_text, value = match.groups()
            labels = dict(METRIC_LABEL.findall(label_text))
            if name not in FS_COUNTERS or labels.get("tier") != "1:fs":
                continue
        else:
            source = CACHE_SOURCE_METRIC.fullmatch(line)
            if source is None:
                continue
            label_text, value = source.groups()
            labels = dict(METRIC_LABEL.findall(label_text))
            if labels.get("source") != "disk":
                continue
            name = "disk_cached_tokens"
        if labels.get("model_name") != MODEL:
            continue
        rank = int(labels["engine"])
        amount = float(value)
        if (rank not in ranks or (rank, name) in seen
                or not amount.is_integer() or amount < 0):
            raise RuntimeError(f"Invalid FS counter {name} for rank {rank}")
        ranks[rank][name] = int(amount)
        seen.add((rank, name))
    return ranks


def counter_deltas(before, after):
    deltas = {rank: {name: after[rank][name] - before[rank][name] for name in FS_COUNTERS}
              for rank in RANKS}
    if any(amount < 0 for counters in deltas.values() for amount in counters.values()):
        raise RuntimeError("FS counters decreased during replay")
    return deltas


def cache_tokens(row):
    return row["usage"]["prompt_tokens_details"]["cached_tokens"]


def phase_metrics(rows):
    return [{
        "rank": row["rank"], "input_tokens": row["input_requested"],
        "cached_tokens": cache_tokens(row), "ttft_s": row["ttft_s"],
        "output_sha256": row["output_ids_sha256"],
    } for row in rows]


class SharedFSReplay(BranchReplay):
    def http(self, path, data=None, *, rank=None, timeout=10):
        if path == "/v1/completions":
            salt = self.cross_rank_salts.get(data["cache_salt"])
            if salt:
                data = dict(data, cache_salt=salt)
        return super().http(path, data, rank=rank, timeout=timeout)

    def tier_metrics(self, phase):
        with self.http("/metrics") as stream:
            lines = [
                line.decode().strip() for line in stream
                if line.startswith((b"vllm:kv_offload_tiering_", b"vllm:prompt_tokens_cached_by_source_total"))
            ]
        counts = fs_counters(lines)
        self.record("tier-metrics.jsonl", dict(phase=phase, fs_counters=counts, lines=lines))
        return counts

    def wait_for_fs_snapshot(self, phase, before, expected_counters, wait_for_fs):
        deadline = time.monotonic() + (15 if wait_for_fs else 0)
        while True:
            snapshot = self.tier_metrics(phase)
            counters = counter_deltas(before, snapshot)
            if all(row[name] > 0 for row in counters.values() for name in expected_counters):
                return snapshot
            if time.monotonic() >= deadline:
                return snapshot
            time.sleep(.5)

    def run(self, pid):
        with self.http("/tokenize", {
            "model": MODEL, "prompt": NOTE * 32, "add_special_tokens": False,
        }, timeout=45) as response:
            tokens = json.load(response)["tokens"]
        if len(set(tokens)) < 2:
            raise RuntimeError("Insufficient source token diversity")
        context = self.args.context
        suffix_length = 1024
        fork = context - 8192
        required = context + max(RANKS) * 256 + suffix_length
        tokens = (tokens * ((required + len(tokens) - 1) // len(tokens)))[:required]
        primes = [tokens[rank * 256:rank * 256 + context] for rank in RANKS]
        branches = []
        for prompt in primes:
            tail = tokens[-suffix_length:].copy()
            if tail[0] == prompt[fork]:
                tail[0] = next(token for token in tail if token != prompt[fork])
            branches.append(prompt[:fork] + tail)
        extensions = [prompt + tokens[-suffix_length:] for prompt in primes]
        cross_lanes = [4 + (source_rank + 1) % 4 for source_rank in RANKS]
        self.cross_rank_salts = {
            f"{self.nonce}-{lane}": f"{self.nonce}-{source_rank}"
            for source_rank, lane in zip(RANKS, cross_lanes, strict=True)
        }
        json_write(self.out / "manifest.json", {
            "service_run": self.args.service_run, "service_pid": pid,
            "prime_tokens": context, "branch_shared_tokens": fork, "suffix_tokens": suffix_length,
            "source_to_target_rank": [[source, lane % 4] for source, lane in zip(RANKS, cross_lanes, strict=True)],
            "tier_settle_seconds": self.args.settle_s,
            "expected_cross_rank_reuse": self.args.expect_cross_rank,
            "input_sha256": sha256(json.dumps([primes, branches, extensions], separators=(",", ":")).encode()).hexdigest(),
        })

        before_prime = self.tier_metrics("before_prime")
        with ThreadPoolExecutor(max_workers=len(RANKS)) as workers:
            prime = self.run_phase(workers, "source_prime", primes, RANKS, output=1)
            time.sleep(self.args.settle_s)
            before_cross = self.wait_for_fs_snapshot(
                "after_prime", before_prime, ("write_bytes_total",), self.args.expect_cross_rank,
            )
            cross = self.run_phase(workers, "cross_rank", branches, cross_lanes)
            wait_for_fs = self.args.expect_cross_rank and all(cache_tokens(row) > 0 for row in cross)
            after_cross = self.wait_for_fs_snapshot(
                "after_cross_rank", before_cross,
                ("read_bytes_total", "disk_cached_tokens"), wait_for_fs,
            )
            same = self.run_phase(workers, "same_rank_extension", extensions, RANKS)
            isolated_lanes = [lane + 4 for lane in cross_lanes]
            isolated = self.run_phase(workers, "fresh_salt", branches, isolated_lanes)
            total_delta = counter_deltas(before_prime, self.tier_metrics("after_fresh_salt"))

        prime_delta = counter_deltas(before_prime, before_cross)
        fs_delta = counter_deltas(before_cross, after_cross)
        ensure_idle(self.snapshot("after_replay"))
        if self.service_pid() != pid:
            raise RuntimeError("Service changed during replay")
        min_reused = fork - 4096
        cross_hits = [cache_tokens(row) for row in cross]
        checks = {
            "source_prime_cold": all(cache_tokens(row) == 0 for row in prime),
            "fresh_salt_cold": all(cache_tokens(row) == 0 for row in isolated),
            "cross_rank_within_common_prefix": all(0 <= n <= fork for n in cross_hits),
            "same_rank_reuses_prime": all(context - 4096 <= cache_tokens(row) <= context for row in same),
            "cross_rank_reuses_shared_prefix": all(min_reused <= n <= fork for n in cross_hits),
            "cross_rank_is_cold": all(n == 0 for n in cross_hits),
            "all_ranks_wrote_prime_to_fs": all(row["write_bytes_total"] > 0 for row in prime_delta.values()),
            "all_ranks_read_from_fs": all(row["read_bytes_total"] > 0 for row in fs_delta.values()),
            "all_ranks_report_disk_cache_hits": all(
                0 < fs_delta[row["rank"]]["disk_cached_tokens"] <= cache_tokens(row)
                for row in cross
            ),
            "no_fs_promote_or_cascade_failures": all(
                not (row["promotion_job_failures_total"] or row["cascade_job_failures_total"])
                for row in total_delta.values()),
        }
        output_comparisons = [
            dict(source_rank=local["rank"], target_rank=remote["rank"],
                 cross_matches_isolated=remote["output_ids_sha256"] == fresh["output_ids_sha256"])
            for remote, local, fresh in zip(cross, same, isolated, strict=True)
        ]
        required = ["source_prime_cold", "fresh_salt_cold", "cross_rank_within_common_prefix",
                    "same_rank_reuses_prime"]
        if self.args.expect_cross_rank:
            required.extend(("cross_rank_reuses_shared_prefix", "all_ranks_read_from_fs",
                             "all_ranks_wrote_prime_to_fs",
                             "all_ranks_report_disk_cache_hits",
                             "no_fs_promote_or_cascade_failures"))
        else:
            required.append("cross_rank_is_cold")
        summary = {
            "checks": checks, "passed_cache_checks": all(checks[name] for name in required),
            "prime_fs_counter_deltas": prime_delta,
            "cross_rank_fs_counter_deltas": fs_delta,
            "replay_fs_counter_deltas": total_delta,
            "output_comparisons": output_comparisons, "cross_rank": phase_metrics(cross),
            "same_rank": phase_metrics(same), "fresh_salt": phase_metrics(isolated),
            "cross_rank_cached_tokens": sum(cross_hits),
        }
        json_write(self.out / "summary.json", summary)
        print(json.dumps(summary), flush=True)
        return summary["passed_cache_checks"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-run", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--context", type=int, choices=(32768, 65536, 98304), default=65536)
    parser.add_argument("--settle-s", type=float, default=8.0)
    parser.add_argument("--expect-cross-rank", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"agentx-peak006-[A-Za-z0-9-]+", args.service_run):
        parser.error("Expected an AgentX peak006 service run")
    if not 0 <= args.settle_s <= 30:
        parser.error("Expected a tier settle delay from 0 to 30 seconds")
    args.service = "http://127.0.0.1:8001"
    args.token_ids = True
    replay = SharedFSReplay(args)
    if not replay.out.is_relative_to(ROOT / "results"):
        parser.error("Output must be under Task4 results")
    pid = replay.service_pid()
    replay.out.mkdir(parents=True, exist_ok=False)
    ensure_idle(replay.snapshot("before_replay"))
    return int(not replay.run(pid))


if __name__ == "__main__":
    raise SystemExit(main())
