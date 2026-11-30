"""Inactive explicit combination; never enabled on current128 candidate."""
import os,json,sys
from task4_indexer_cap128_next.extension import Cap128WorkerExtension
class Cap128ReserveWorkerExtension(Cap128WorkerExtension):
 def init_worker_extension(self):
  super().init_worker_extension()
  from .reserve import install
  state=install()
  print("[task4-transient-reserve] "+json.dumps(dict(state,pid=os.getpid(),data_parallel_rank=self.vllm_config.parallel_config.data_parallel_rank)),file=sys.stderr,flush=True)
 def task4_transient_reserve_status(self):
  from .reserve import install
  return dict(install(),pid=os.getpid(),data_parallel_rank=self.vllm_config.parallel_config.data_parallel_rank)
