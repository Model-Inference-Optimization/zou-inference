"""Keep the exact reserve2g extension, then install the startup-only observer.
This package never sets Torch threads or mutates a running model. A fresh model
candidate must explicitly choose OMP/OPENBLAS/MKL=1 before process launch.
"""
from task4_transient_reserve_next.extension import Cap128ReserveWorkerExtension
from task4_thread_policy_observe_next.extension import _install_observer, _status
class ThreadObservedReserve2gWorkerExtension(Cap128ReserveWorkerExtension):
 def init_worker_extension(self):
  super().init_worker_extension()
  _install_observer()
 def task4_thread_policy_runtime_status(self):
  return dict(_status(),data_parallel_rank=self.vllm_config.parallel_config.data_parallel_rank)
