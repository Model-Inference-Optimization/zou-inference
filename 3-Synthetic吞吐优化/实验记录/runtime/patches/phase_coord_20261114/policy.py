"""CPU scheduling policy: coalesce sparse per-rank prefills, preserve decode work."""
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class Snapshot:
    prefill: int = 0
    decode: int = 0
    waiting: int = 0
    @property
    def pending(self):
        return self.prefill > 0 or self.waiting > 0
    @property
    def prefill_only(self):
        return self.pending and self.decode == 0

@dataclass(frozen=True)
class Decision:
    allow: bool
    reason: str
    pending_since: int
    demand_mask: int
    wait_ns: int = 0
    coordinated: bool = True

REASONS = ("none", "decode_only", "prefill_only_rank", "all_ranks_ready",
           "coalesce", "age_release", "timeout_native", "epoch_native",
           "pause_native", "uninitialized_native", "lock_native", "wall_coalesce", "wall_age_release")

def choose(snapshots, step, pending_since=-1, max_delay=2):
    """All peers use one immutable CPU decision; no request/token mutations.

    Waiting queues are conservative demand signals. Their actual cache hits,
    connector readiness and allocations remain owned by native schedule().
    A rank with only prefills forces release, so this policy never creates
    a zero-work rank merely to wait for a phase.
    """
    if step < 0 or max_delay < 0 or not snapshots:
        raise ValueError("invalid phase input")
    mask = sum(1 << i for i, s in enumerate(snapshots) if s.pending)
    if mask == 0:
        return Decision(False, "decode_only", -1, mask)
    if any(s.prefill_only for s in snapshots):
        return Decision(True, "prefill_only_rank", -1, mask)
    if mask == (1 << len(snapshots)) - 1:
        return Decision(True, "all_ranks_ready", -1, mask)
    first = step if pending_since < 0 else min(step, pending_since)
    # Three-ready-rank cohorts get at most one intervening decode step;
    # smaller cohorts can accumulate for the requested maximum age.
    delay = min(max_delay, 1) if mask.bit_count() >= len(snapshots) - 1 else max_delay
    if step - first >= delay:
        return Decision(True, "age_release", -1, mask)
    return Decision(False, "coalesce", first, mask)
