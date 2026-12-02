"""Bound the extra queue work paid for long AgentX prefix reuse."""

import json
import os
import sys
import time

from task4_workload_router import routing


MIN_PREFIX_TOKENS = 32_768
MIN_PREFIX_ADVANTAGE = 16_384
MAX_SCORE_PENALTY = 8_192
MAX_KV_USAGE = 0.70
MAX_WAITING_REQUESTS = 2


class AgentXAffinityRouter(routing.WorkloadRouter):
    def choose_work(self, keys, prompt_tokens, loads, snapshots, tie_start=0, now=None):
        now = time.monotonic() if now is None else now
        selected, depth, scores = super().choose_work(
            keys, prompt_tokens, loads, snapshots, tie_start, now,
        )
        if not keys or prompt_tokens <= MIN_PREFIX_TOKENS:
            return selected, depth, scores

        # Use the same prefix lifetime and invalidation feedback as the parent.
        matches = self.matches(keys, len(loads), now)
        baseline_prefix = min(prompt_tokens - 1, depth)
        pending_by_rank = [set() for _ in loads]
        for request_id, pending in self.pending.items():
            if 0 <= pending.rank < len(loads):
                pending_by_rank[pending.rank].add(routing.request_key(request_id))
        candidates = []
        for rank, (waiting, running, kv, inflight) in enumerate(loads):
            if rank == selected:
                continue
            snapshot = snapshots[rank]
            prefix = min(prompt_tokens - 1, matches[rank])
            penalty = scores[rank] - scores[selected]
            active = snapshot["requests"].keys() | pending_by_rank[rank]
            if (
                prefix >= MIN_PREFIX_TOKENS
                and prefix - baseline_prefix >= MIN_PREFIX_ADVANTAGE
                and penalty <= MAX_SCORE_PENALTY
                and waiting <= MAX_WAITING_REQUESTS
                and max(waiting + running, inflight, len(active)) < snapshot["max_seqs"]
                and max(kv, snapshot["kv"]) <= MAX_KV_USAGE
            ):
                candidates.append(rank)
        if not candidates:
            return selected, depth, scores

        rank = min(
            candidates,
            key=lambda index: (-matches[index], scores[index], (index - tie_start) % len(loads)),
        )
        self.counts["long_prefix_overrides"] += 1
        try:
            print(
                "[task4-agentx-affinity] " + json.dumps({
                    "monotonic_ns": time.monotonic_ns(),
                    "from_rank": selected,
                    "to_rank": rank,
                    "original_prefix_tokens": baseline_prefix,
                    "preferred_prefix_tokens": min(prompt_tokens - 1, matches[rank]),
                    "score_penalty": scores[rank] - scores[selected],
                    "preferred_kv_usage": max(loads[rank][2], snapshots[rank]["kv"]),
                }, separators=(",", ":")),
                file=sys.stderr,
                flush=True,
            )
        except OSError:
            self.counts["long_prefix_log_errors"] += 1
        return rank, matches[rank], scores


def install():
    if os.environ.get("TASK4_WORKLOAD_ROUTER") != "1":
        return
    routing.WorkloadRouter = AgentXAffinityRouter
    routing.install()
    print("[task4-agentx-affinity] long-prefix placement installed", file=sys.stderr, flush=True)
