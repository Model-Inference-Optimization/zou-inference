"""Opt-in native AsyncScheduler subclass; loaded via --scheduler-cls."""
from __future__ import annotations
import json,sys
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from nonadaptive_varlen_20261114.overlay import eligible
from .policy import PrefillPlanner
from .source import compile_schedule,verify_sources

class CompositionPrefillScheduler(AsyncScheduler):
    schedule=compile_schedule(Scheduler.schedule)

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if not eligible(self.vllm_config):
            raise RuntimeError("Expected qualified task3 TP1 DP4 EP4 native K3/DBO profile")
        if (self.policy.name.lower()!="fcfs" or not self.scheduler_config.enable_chunked_prefill
                or self.need_mamba_block_aligned_split or self.lora_config is not None
                or self.dynamic_sd_lookup is not None or self.max_num_scheduled_tokens!=8192
                or self.max_num_active_reqs!=32):
            raise RuntimeError("Unreviewed scheduler configuration")
        self._task3_planner=PrefillPlanner()
        print("[task3-composition-prefill] "+json.dumps({
            "installed":True,"class":type(self).__name__,"native_async":True,
            "source_pins":verify_sources(),"token_capacity":8192,"max_seqs":32,
            "prefill_min_rows":1024,"nonfinal_chunk_max":4096,"align":256,
            "zero_GPU_changes":True,"GPU_qualified":False}),file=sys.stderr,flush=True)

    def _task3_observe(self,plan,output):
        stats=self._task3_planner.observe(plan,output)
        if stats["steps"]%128==0:
            print("[task3-composition-prefill-stats] "+json.dumps(stats),file=sys.stderr,flush=True)
