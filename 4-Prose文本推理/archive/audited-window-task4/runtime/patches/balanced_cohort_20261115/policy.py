"""Slot-aware capacity cohorts; do not release at one suffix when two fit."""
from dataclasses import dataclass
from phase_coord_20261114.policy import Decision, Snapshot
from cohort_admission_20261115.policy import choose_cohort as capacity_choose

@dataclass(frozen=True)
class QuotaDecision(Decision):
    prefill_quota: int = -1

def admissible_snapshot(prefill, decode, waiting, streaming=0, max_active=32):
    if min(prefill, decode, waiting, streaming, max_active) < 0:
        raise ValueError("negative request count")
    free = max(0, max_active-prefill-decode-streaming)
    return Snapshot(prefill, decode, min(waiting, free))

def choose_cohort(snapshots, step, pending_since=-1, max_wait_ns=5_000_000_000,
                  now_ns=None, token_budget=8448, prefill_rows=4096):
    # Keep the existing wall-age/occupancy policy, but feed admissible demand.
    # Current capacity fits two complete 4K suffixes plus all K3 decode rows.
    # A single suffix on every rank is no longer an immediate release signal.
    return capacity_choose(snapshots, step, pending_since, max_wait_ns, now_ns,
                           token_budget, prefill_rows)

def admission_quota(snapshots, rank, token_budget=8448, prefill_rows=4096):
    if not 0 <= rank < len(snapshots):
        raise ValueError("rank")
    # Cold or running prefills need native chunk progress, including warmup.
    if any(s.prefill or s.prefill_only for s in snapshots):
        return -1
    capacity = max(1, token_budget//(prefill_rows+3))
    ready = [min(capacity,s.waiting) for s in snapshots]
    positive = [n for n in ready if n > 0]
    if not ready[rank] or not positive:
        return 0
    return min(positive)
