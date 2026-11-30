"""Task3 isolated slot-aware cohort scheduler."""
from collections import Counter
import json,sys
from vllm.v1.core.sched.scheduler import Scheduler
from whole_prefill_20261115 import scheduler as base
from .coordinator import BalancedCohortCoordinator
from .policy import admissible_snapshot
from .source import compile_schedule
base.SharedCoordinator=BalancedCohortCoordinator

class BalancedCohortScheduler(base.WholePrefillScheduler):
    schedule=compile_schedule(Scheduler.schedule)

    def __init__(self,*args,**kwargs):
        self._task3_slot_stats=Counter()
        super().__init__(*args,**kwargs)
        print("[task3-balanced-cohort] "+json.dumps({
            "rank":self.vllm_config.parallel_config.data_parallel_rank,
            "slot_aware":True,"per_rank_immutable_quota":True,
            "admit_before_KV_allocation":True,"complete_suffix":4096,
            "coordinated_cadence":True}),file=sys.stderr,flush=True)

    def phase_snapshot(self):
        prefill=sum(bool(r.is_prefill_chunk) for r in self.running)
        decode=len(self.running)-prefill
        _,waiting=self.get_request_counts()
        result=admissible_snapshot(prefill,decode,waiting,
                                  self.num_waiting_for_streaming_input,
                                  self.max_num_active_reqs)
        self._task3_slot_stats["snapshots"]+=1
        if waiting>result.waiting:
            self._task3_slot_stats["slot_limited_snapshot"]+=1
        return result

    def _task3_observe_whole(self,output,remaining):
        super()._task3_observe_whole(output,remaining)
        if self._task3_whole_stats["steps"]%128==0:
            print("[task3-balanced-cohort-stats] "+json.dumps({
                "rank":self.vllm_config.parallel_config.data_parallel_rank,
                **dict(self._task3_slot_stats)}),file=sys.stderr,flush=True)
