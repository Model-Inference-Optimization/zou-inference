"""Opt-in DP-engine hook, outside GPU worker and native collective paths."""
from __future__ import annotations
from collections import Counter
import json
import sys
from .phase_policy import Decision
from .phase_source import verify_sources

_INSTALLED = False

def make_core_step(original):
    def phase_step(core):
        scheduler = core.scheduler
        if not hasattr(scheduler, "_task3_phase_client"):
            return original(core)
        if (getattr(core,"pending_pause",False)
                or getattr(core,"ignore_start_dp_wave",False)
                or not getattr(core,"engines_running",True)):
            decision = Decision(True,"pause_native",-1,0,coordinated=False)
        else:
            decision = scheduler._task3_phase_client.exchange(
                core.current_wave, core.step_counter, scheduler.phase_snapshot())
        scheduler._task3_phase_defer = not decision.allow
        scheduler._task3_phase_last = decision
        result = original(core)
        stats = scheduler._task3_phase_stats
        stats[decision.reason] += 1
        if decision.demand_mask:
            stats["pending_mask_"+str(decision.demand_mask)] += 1
            stats["prefill_phase_release" if decision.allow else "prefill_phase_defer"] += 1
            stats["released_pending_ranks" if decision.allow else "deferred_pending_ranks"] += decision.demand_mask.bit_count()
        stats["steps"] += 1
        stats["coord_wait_ns"] += decision.wait_ns
        stats["coord_wait_ns_max"] = max(stats["coord_wait_ns_max"],decision.wait_ns)
        if stats["steps"] % 128 == 0:
            print("[task3-phase-coord-stats] "+json.dumps({
                "rank": core.dp_rank, **dict(stats)}), file=sys.stderr,flush=True)
        return result
    phase_step._task3_phase_coord = True
    return phase_step

def install():
    global _INSTALLED
    if _INSTALLED:
        return
    verify_sources()
    from vllm.v1.engine.core import DPEngineCoreProc
    original = DPEngineCoreProc._process_engine_step
    if getattr(original,"_task3_phase_coord",False):
        raise RuntimeError("unexpected existing phase hook")
    DPEngineCoreProc._process_engine_step = make_core_step(original)
    _INSTALLED = True
