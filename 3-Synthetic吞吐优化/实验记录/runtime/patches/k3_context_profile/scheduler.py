"""K3/q4 classification with the selected 8576-budget 30s cohort scheduler."""
from .profile import install_profile_bindings
install_profile_bindings()
from cohort_window.scheduler import ExtendedCohortScheduler
from balanced_cohort_20261115.source import compile_schedule
from vllm.v1.core.sched.scheduler import Scheduler
import json,sys

class K3ContextScheduler(ExtendedCohortScheduler):
    schedule = compile_schedule(Scheduler.schedule)
    def _task3_observe_whole(self,output,remaining):
        stats = self._task3_whole_stats
        stats["steps"] += 1
        stats["scheduled_rows"] += output.total_num_scheduled_tokens
        for rid,n in output.num_scheduled_tokens.items():
            rem = remaining.get(rid,0)
            if rem>4:
                stats["prefill_segments"] += 1
                stats["prefill_rows"] += n
                if rem<=4096:
                    stats["whole_prefill" if n>=rem else "split_short_prefill"] += 1
            else:
                stats["decode_or_short_rows"] += n
        if stats["steps"]%128==0:
            print("[syn-k3-whole-prefill-stats] "+json.dumps({
                "rank":self.vllm_config.parallel_config.data_parallel_rank,**dict(stats)}),
                file=sys.stderr,flush=True)
