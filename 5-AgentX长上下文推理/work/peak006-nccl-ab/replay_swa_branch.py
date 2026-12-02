"""Replay extended, interior-branching, and salt-isolated AgentX prefixes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

from replay_agentx_peak006_mixed import MODEL, NOTE, RANKS, ROOT, Replay, ensure_idle, json_write, summarize

PRIME_TOKENS = 196_608
BRANCH_TOKENS = 163_840 + 768
SUFFIX_TOKENS = 1_024
OUTPUT_TOKENS = 32


class BranchReplay(Replay):
    def run_phase(self, executor, name, prompts, lanes, output=OUTPUT_TOKENS):
        futures = [
            executor.submit(self.request, name, lane, prompt, output)
            for lane, prompt in zip(lanes, prompts, strict=True)
        ]
        rows = [future.result() for future in futures]
        if not all(row["ok"] for row in rows):
            raise RuntimeError(f"{name} request failed, see requests.jsonl")
        return rows

    def run(self, pid):
        with self.http("/tokenize", {
            "model": MODEL, "prompt": NOTE * 64, "add_special_tokens": False,
        }, timeout=45) as response:
            tokens = json.load(response)["tokens"]
        if len(set(tokens)) < 2:
            raise RuntimeError("Insufficient source token diversity")
        required = PRIME_TOKENS + max(RANKS) * 256 + SUFFIX_TOKENS
        tokens = (tokens * ((required + len(tokens) - 1) // len(tokens)))[:required]
        primes = [tokens[rank * 256:rank * 256 + PRIME_TOKENS] for rank in RANKS]
        suffix = tokens[-SUFFIX_TOKENS:]
        extensions = [prompt + suffix for prompt in primes]
        branches = []
        for prompt in primes:
            branch_suffix = suffix.copy()
            if branch_suffix[0] == prompt[BRANCH_TOKENS]:
                branch_suffix[0] = next(token for token in suffix if token != branch_suffix[0])
            branches.append(prompt[:BRANCH_TOKENS] + branch_suffix)

        json_write(self.out / "manifest.json", {
            "service_run": self.args.service_run,
            "service_pid": pid,
            "prime_tokens": PRIME_TOKENS,
            "branch_shared_tokens": BRANCH_TOKENS,
            "suffix_tokens": SUFFIX_TOKENS,
            "output_tokens": OUTPUT_TOKENS,
            "token_inputs_sha256": hashlib.sha256(
                json.dumps([primes, extensions, branches], separators=(",", ":")).encode()
            ).hexdigest(),
        })
        with ThreadPoolExecutor(max_workers=len(RANKS)) as executor:
            rows = {
                "prime": self.run_phase(executor, "prime", primes, RANKS, output=1),
                "branch": self.run_phase(executor, "branch", branches, RANKS),
                "extension": self.run_phase(executor, "extension", extensions, RANKS),
                "isolated": self.run_phase(executor, "isolated", branches,
                                           [rank + len(RANKS) for rank in RANKS]),
                "repeat": self.run_phase(executor, "repeat", branches, RANKS),
            }

        ensure_idle(self.snapshot("end"))
        if self.service_pid() != pid:
            raise RuntimeError("Service changed during replay")
        summary = {}
        for phase, records in rows.items():
            stats = summarize(records)
            stats["cache_by_rank"] = {
                row["rank"]: row["usage"]["prompt_tokens_details"]["cached_tokens"] for row in records
            }
            stats["output_sha256_by_rank"] = {row["rank"]: row["output_ids_sha256"] for row in records}
            summary[phase] = stats

        cache_and_output_checks = {
            "prime_cold": summary["prime"]["cached_tokens"] == 0,
            "isolation_cold": summary["isolated"]["cached_tokens"] == 0,
            "branch_hit_within_shared_prefix": all(
                0 <= hit <= BRANCH_TOKENS for hit in summary["branch"]["cache_by_rank"].values()
            ),
            "extension_reuses_prompt": all(
                PRIME_TOKENS - 512 <= hit <= PRIME_TOKENS
                for hit in summary["extension"]["cache_by_rank"].values()
            ),
            "repeat_reuses_branch": all(
                BRANCH_TOKENS + SUFFIX_TOKENS - 512 <= hit < BRANCH_TOKENS + SUFFIX_TOKENS
                for hit in summary["repeat"]["cache_by_rank"].values()
            ),
            "branch_matches_isolation": (
                summary["branch"]["output_sha256_by_rank"] == summary["isolated"]["output_sha256_by_rank"]
            ),
            "repeat_matches_branch": (
                summary["repeat"]["output_sha256_by_rank"] == summary["branch"]["output_sha256_by_rank"]
            ),
        }
        summary["checks"] = cache_and_output_checks
        summary["passed"] = all(cache_and_output_checks.values())
        json_write(self.out / "summary.json", summary)
        print(json.dumps(summary), flush=True)
        return summary["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-run", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"agentx-peak006-[A-Za-z0-9-]+", args.service_run):
        parser.error("Expected an AgentX peak006 service run")
    args.service = "http://127.0.0.1:8001"
    args.token_ids = True
    replay = BranchReplay(args)
    if not replay.out.is_relative_to(ROOT / "results"):
        parser.error("Output must be under Task4 results")
    pid = replay.service_pid()
    replay.out.mkdir(parents=True, exist_ok=False)
    ensure_idle(replay.snapshot("start"))
    return int(not replay.run(pid))


if __name__ == "__main__":
    raise SystemExit(main())
