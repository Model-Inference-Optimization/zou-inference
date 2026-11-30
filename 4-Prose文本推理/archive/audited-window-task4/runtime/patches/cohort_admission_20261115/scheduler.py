"""Fresh-process composition; installed native classes remain on disk unchanged."""
import json,sys
from whole_prefill_20261115 import scheduler as base
from .coordinator import CohortAdmissionCoordinator
base.SharedCoordinator=CohortAdmissionCoordinator
class CohortAdmissionScheduler(base.WholePrefillScheduler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        print('[task3-cohort-admission] '+json.dumps({
            'rank':self.vllm_config.parallel_config.data_parallel_rank,
            'token_budget':8448,'fixed_suffix_rows':4096,
            'max_wait_ms':self._task3_phase_client.max_wait_ns/1e6,
            'decode_continues_while_collecting':True,
            'native_queue_and_cache_allocation':True}),file=sys.stderr,flush=True)
