"""Observe actual worker Torch threads after upstream steady-serving transition."""
import importlib,json,os,sys
from task4_indexer_cap128_next.extension import Cap128WorkerExtension
_STATE=None

def _install_observer():
 global _STATE
 if _STATE is not None:raise RuntimeError('Thread observer already installed')
 worker=importlib.import_module('vllm.v1.worker.gpu_worker')
 original=worker.set_torch_threads_for_runtime
 calls=[]
 def observed():
  result=original()
  import torch
  row=dict(pid=os.getpid(),torch_num_threads=torch.get_num_threads(),environment={key:os.environ.get(key) for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},generation=os.environ.get('TASK4_LAUNCH_GENERATION'),stage='after-upstream-worker-runtime-thread-transition')
  calls.append(row)
  print('[task4-worker-runtime-threads] '+json.dumps(row,sort_keys=True),file=sys.stderr,flush=True)
  return result
 worker.set_torch_threads_for_runtime=observed
 _STATE=dict(calls=calls,patched=observed)

def _status():
 import torch
 if _STATE is None:raise RuntimeError('Thread observer not installed')
 worker=importlib.import_module('vllm.v1.worker.gpu_worker')
 if worker.set_torch_threads_for_runtime is not _STATE['patched']:raise RuntimeError('Thread observer reference drift')
 return dict(pid=os.getpid(),torch_num_threads=torch.get_num_threads(),calls=list(_STATE['calls']),generation=os.environ.get('TASK4_LAUNCH_GENERATION'))

class ThreadObservedCap128WorkerExtension(Cap128WorkerExtension):
 def init_worker_extension(self):
  super().init_worker_extension()
  _install_observer()
 def task4_thread_policy_runtime_status(self):
  return dict(_status(),data_parallel_rank=self.vllm_config.parallel_config.data_parallel_rank)
