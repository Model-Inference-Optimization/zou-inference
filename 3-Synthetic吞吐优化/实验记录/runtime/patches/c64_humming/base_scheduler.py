"""Opt-in CPU phase coordinator plus task3 native AsyncScheduler."""
from __future__ import annotations
from collections import Counter
import json
import os
from pathlib import Path
import sys
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from .overlay import eligible
from .coordinator import ExtendedCohortCoordinator as SharedCoordinator
from .core_hook import install
from .phase_policy import Snapshot
from .source import compile_schedule, verify_sources

class WholePrefillScheduler(AsyncScheduler):
    schedule = compile_schedule(Scheduler.schedule)

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if not eligible(self.vllm_config):
            raise RuntimeError("Expected task3 TP1 DP4 EP4 K4/DBO runtime")
        if self.max_num_scheduled_tokens != 8576 or self.max_num_active_reqs != 32:
            raise RuntimeError("Expected native token8576 seq32 scheduler limits")
        if os.environ.get("TASK3_PHASE_COORD") != "1":
            raise RuntimeError("phase coordinator requires explicit opt-in")
        p = self.vllm_config.parallel_config
        if p.data_parallel_size_local != 4 or p.enable_fault_tolerance:
            raise RuntimeError("candidate reviewed for four local non-elastic DP engines")
        directory = Path(os.environ["TASK3_PHASE_RUN_DIR"]).resolve()
        from .paths import require_server_layout
        if not directory.is_relative_to(require_server_layout()/'runtime/cache'):
            raise RuntimeError("phase state must stay inside task3 runtime/cache")
        self._task3_phase_client = SharedCoordinator(directory,p.data_parallel_rank,
            timeout_ms=float(os.environ.get("TASK3_PHASE_TIMEOUT_MS","3")),
            max_delay=int(os.environ.get("TASK3_PHASE_MAX_DELAY_STEPS","2")),
            policy=os.environ.get("TASK3_PHASE_POLICY","steps"),
            max_wait_ms=float(os.environ.get("TASK3_PHASE_MAX_WAIT_MS","100")))
        self._task3_phase_defer = False
        self._task3_phase_stats = Counter()
        self._task3_whole_stats = Counter()
        install()
        print("[task3-phase-coord] "+json.dumps({
            "rank":p.data_parallel_rank,"installed":True,"source_pins":verify_sources(),
            "coordinator":"CPU mmap/flock before engine step","new_GPU_collectives":0,
            "worker_forward_changes":0,"harness_changes":0,
            "policy":self._task3_phase_client.policy,
            "max_wait_ms":self._task3_phase_client.max_wait_ns/1e6,
            "max_delay_steps":self._task3_phase_client.max_delay,
            "timeout_ms":self._task3_phase_client.timeout_ns/1e6,
            "GPU_qualified":False}),file=sys.stderr,flush=True)

    def phase_snapshot(self):
        prefill = sum(bool(r.is_prefill_chunk) for r in self.running)
        decode = len(self.running)-prefill
        _,waiting = self.get_request_counts()
        return Snapshot(prefill,decode,waiting)

    def _task3_observe_whole(self,output,remaining):
        stats=self._task3_whole_stats
        stats["steps"]+=1
        stats["scheduled_rows"]+=output.total_num_scheduled_tokens
        for rid,n in output.num_scheduled_tokens.items():
            rem=remaining.get(rid,0)
            if rem>5:
                stats["prefill_segments"]+=1
                stats["prefill_rows"]+=n
                if rem<=4096:stats["whole_prefill" if n>=rem else "split_short_prefill"]+=1
            else:stats["decode_or_short_rows"]+=n
        if stats["steps"]%128==0:
            print("[task3-whole-prefill-stats] "+json.dumps({"rank":self.vllm_config.parallel_config.data_parallel_rank,**dict(stats)}),file=sys.stderr,flush=True)
