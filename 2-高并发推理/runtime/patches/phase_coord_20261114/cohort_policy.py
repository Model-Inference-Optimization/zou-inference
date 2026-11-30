"""Opt-in wall-clock cohorting scaled by decode backlog and pending rank mask."""
from __future__ import annotations
import time
from .policy import Decision

def choose_cohort(snapshots, step, pending_since=-1, max_wait_ns=100_000_000,
                  now_ns=None):
    if step < 0 or not snapshots or max_wait_ns < 0:
        raise ValueError("invalid wall cohort input")
    now = time.monotonic_ns() if now_ns is None else now_ns
    world = len(snapshots)
    mask = sum(1 << i for i,s in enumerate(snapshots) if s.pending)
    if not mask:
        return Decision(False,"decode_only",-1,mask)
    if any(s.prefill_only for s in snapshots):
        return Decision(True,"prefill_only_rank",-1,mask)
    if mask == (1 << world)-1:
        return Decision(True,"all_ranks_ready",-1,mask)
    first = now if pending_since < 0 else min(now,pending_since)
    # 128 live decodes can make productive progress during collection. As
    # decode occupancy falls, reduce the delay quadratically. As other ranks
    # join the cohort, release pressure increases continuously with its size.
    # At near-full decode occupancy: one pending rank gets about 100 ms,
    # two about 66 ms, three about 33 ms, all four release immediately.
    occupancy = min(1.0,sum(s.decode for s in snapshots)/(world*32))
    sparsity = (world-mask.bit_count())/max(1,world-1)
    target = int(max_wait_ns*occupancy*occupancy*sparsity)
    if now-first >= target:
        return Decision(True,"wall_age_release",-1,mask)
    return Decision(False,"wall_coalesce",first,mask)
