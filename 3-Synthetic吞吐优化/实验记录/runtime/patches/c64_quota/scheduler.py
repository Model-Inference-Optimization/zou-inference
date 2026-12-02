"""Selected K4 scheduler with bounded release observations and opt-in ownquota."""
import json,os,sys,time
from collections import Counter
from cohort_window.scheduler import ExtendedCohortScheduler
from balanced_k4_20261115 import base_scheduler
from .coordinator import QuotaCoordinator,verify_sources
verify_sources()
base_scheduler.SharedCoordinator=QuotaCoordinator
class QuotaScheduler(ExtendedCohortScheduler):
    def __init__(self,*args,**kwargs):
        self._c64_quota_events=0
        self._c64_quota_dropped=0
        self._c64_quota_limit=int(os.environ.get("SYN_C64_QUOTA_LOG_LIMIT","2048"))
        if not 1<=self._c64_quota_limit<=10000:
            raise ValueError("Bounded release logging required")
        super().__init__(*args,**kwargs)

    def schedule(self,*args,**kwargs):
        self._c64_quota_began_ns=time.monotonic_ns()
        self._c64_quota_new_before=self._task3_slot_stats["new_prefills"]
        return super().schedule(*args,**kwargs)

    def _task3_observe_whole(self,output,remaining):
        super()._task3_observe_whole(output,remaining)
        event=self._task3_phase_client.last_release
        prefills=[(rid,n) for rid,n in output.num_scheduled_tokens.items() if remaining.get(rid,0)>5]
        if event is None and not prefills:
            return
        if self._c64_quota_events>=self._c64_quota_limit:
            self._c64_quota_dropped+=1
            return
        self._c64_quota_events+=1
        row=dict(event or {},event="release_schedule",rank=self.vllm_config.parallel_config.data_parallel_rank,
            observed_release=event is not None,scheduler_step=self.current_step,
            scheduled_rows=output.total_num_scheduled_tokens,
            scheduled_prefill_requests=len(prefills),scheduled_prefill_rows=sum(n for _,n in prefills),
            scheduled_decode_requests=len(output.num_scheduled_tokens)-len(prefills),
            scheduled_decode_rows=sum(n for rid,n in output.num_scheduled_tokens.items() if remaining.get(rid,0)<=5),
            new_prefills=self._task3_slot_stats["new_prefills"]-self._c64_quota_new_before,
            schedule_cpu_us=(time.monotonic_ns()-self._c64_quota_began_ns)/1000,
            event_index=self._c64_quota_events,dropped_events=self._c64_quota_dropped,
            timing_scope="CPU scheduler only; not GPU step or inference latency")
        print("[syn-c64-quota] "+json.dumps(row,sort_keys=True),file=sys.stderr,flush=True)
