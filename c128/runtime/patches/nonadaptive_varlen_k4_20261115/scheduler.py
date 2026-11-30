"""Task3 K4 phase coordinator composed with the native AsyncScheduler."""
from __future__ import annotations
from collections import Counter
import json
import os
from pathlib import Path
import sys
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from nonadaptive_varlen_k4_20261115.overlay import eligible
from phase_coord_20261114.coordinator import SharedCoordinator
from phase_coord_20261114.core_hook import install
from phase_coord_20261114.policy import Snapshot
from phase_coord_20261114.source import compile_schedule, verify_sources


class PhaseCoordinatedK4Scheduler(AsyncScheduler):
    schedule = compile_schedule(Scheduler.schedule)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not eligible(self.vllm_config):
            raise RuntimeError("Expected task3 TP1 DP4 EP4 K4/DBO runtime")
        if self.max_num_scheduled_tokens != 8192 or self.max_num_active_reqs != 32:
            raise RuntimeError("Expected native token8192 seq32 scheduler limits")
        if os.environ.get("TASK3_PHASE_COORD") != "1":
            raise RuntimeError("phase coordinator requires explicit opt-in")
        p = self.vllm_config.parallel_config
        if p.data_parallel_size_local != 4 or p.enable_fault_tolerance:
            raise RuntimeError("candidate reviewed for four local non-elastic DP engines")
        directory = Path(os.environ["TASK3_PHASE_RUN_DIR"]).resolve()
        if not directory.is_relative_to(Path("/home/zoujiarui/aiinfra/task3/runtime/cache")):
            raise RuntimeError("phase state must stay inside task3 runtime/cache")
        self._task3_phase_client = SharedCoordinator(
            directory, p.data_parallel_rank,
            timeout_ms=float(os.environ.get("TASK3_PHASE_TIMEOUT_MS", "3")),
            max_delay=int(os.environ.get("TASK3_PHASE_MAX_DELAY_STEPS", "2")),
            policy=os.environ.get("TASK3_PHASE_POLICY", "steps"),
            max_wait_ms=float(os.environ.get("TASK3_PHASE_MAX_WAIT_MS", "100")))
        self._task3_phase_defer = False
        self._task3_phase_stats = Counter()
        install()
        print("[task3-phase-coord-k4] " + json.dumps({
            "rank": p.data_parallel_rank, "installed": True,
            "source_pins": verify_sources(),
            "coordinator": "CPU mmap/flock before engine step",
            "new_GPU_collectives": 0, "worker_forward_changes": 0,
            "harness_changes": 0,
            "policy": self._task3_phase_client.policy,
            "max_wait_ms": self._task3_phase_client.max_wait_ns / 1e6,
            "max_delay_steps": self._task3_phase_client.max_delay,
            "timeout_ms": self._task3_phase_client.timeout_ns / 1e6,
            "GPU_qualified": False}), file=sys.stderr, flush=True)

    def phase_snapshot(self):
        prefill = sum(bool(r.is_prefill_chunk) for r in self.running)
        decode = len(self.running) - prefill
        _, waiting = self.get_request_counts()
        return Snapshot(prefill, decode, waiting)
