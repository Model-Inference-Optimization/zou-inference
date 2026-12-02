"""Small nativeDBOv5 child; PV loads before model; all other installers intact."""
import json,os
from pathlib import Path
from nativedbo.worker import NativeDBOWorker
from .contracts import PACKAGE,RESULTS,WORKER,verify,sha,require
from . import runtime

class NativePVWorker(NativeDBOWorker):
 def init_worker_extension(self):
  verify();p=self.vllm_config.parallel_config
  require(p.worker_extension_cls==WORKER,'Exact fresh PV child')
  self._pv=runtime.install(self)
  p.worker_extension_cls='nativedbo.worker.NativeDBOWorker'
  try:super().init_worker_extension()
  finally:p.worker_extension_cls=WORKER
  print('[native-dbo-pv] '+json.dumps(dict(active=True,rank=p.data_parallel_rank,generation=os.environ['TASK4_LAUNCH_GENERATION'],manifest=sha(PACKAGE/'manifest.json'),PV=self._pv)),flush=True)
 def task4_attention_native_status(self):return runtime.status()
 def task4_native_dbo_status(self,directory=None):
  row=super().task4_native_dbo_status(None);row['native_pv']=runtime.status()
  if directory is not None:
   p=Path(directory).resolve();require(p.parent==RESULTS/row['generation']and p.name.startswith('dbo-status-'),'Own fresh PV status')
   p.mkdir(exist_ok=True)
   with(p/('rank'+str(row['rank'])+'.json')).open('x')as f:json.dump(row,f,indent=2)
  return row
