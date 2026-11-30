"""Accumulate useful per-rank prefill work while existing requests decode."""
from __future__ import annotations
import time
from phase_coord_20261114.policy import Decision

def choose_cohort(snapshots, step, pending_since=-1, max_wait_ns=5_000_000_000,
                  now_ns=None, token_budget=8448, prefill_rows=4096):
    if step < 0 or not snapshots or max_wait_ns < 0 or prefill_rows <= 0:
        raise ValueError('invalid cohort inputs')
    if any(min(s.prefill,s.decode,s.waiting)<0 for s in snapshots):
        raise ValueError('negative queue size')
    now=time.monotonic_ns() if now_ns is None else now_ns
    world=len(snapshots)
    mask=sum(1<<i for i,s in enumerate(snapshots) if s.pending)
    if not mask:return Decision(False,'decode_only',-1,0)
    # Complete already-started prefills; never delay a rank's only runnable work.
    if any(s.prefill>0 or s.prefill_only for s in snapshots):
        return Decision(True,'prefill_only_rank',-1,mask)
    # Fixed 4K suffixes are part of this task's workload. Derive useful work
    # from token capacity, independently of the number of execution lanes.
    target=max(1,token_budget//(prefill_rows+3))
    ready=[min(s.waiting,target) for s in snapshots]
    if all(n>=target for n in ready):
        return Decision(True,'all_ranks_ready',-1,mask)
    first=now if pending_since<0 else min(now,pending_since)
    occupancy=min(1.0,sum(s.decode for s in snapshots)/(world*32))
    fill=sum(ready)/(world*target)
    coverage=mask.bit_count()/world
    # Less decode means less productive work during collection. Larger
    # cohorts release sooner; the absolute maximum age always remains bounded.
    pressure=1.0-0.5*fill*coverage
    deadline=int(max_wait_ns*occupancy*occupancy*pressure)
    if now-first>=deadline:
        return Decision(True,'wall_age_release',-1,mask)
    return Decision(False,'wall_coalesce',first,mask)
