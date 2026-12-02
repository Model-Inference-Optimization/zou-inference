"""Fresh nativeDBO V5 child with real unpadded ragged lane metadata."""
import json,os
from pathlib import Path
from nativedbo.worker import NativeDBOWorker
from .contracts import PACKAGE,verify,sha,require
from . import runtime
WORKER='raggeddbo.worker.RaggedDBOWorker'
class RaggedDBOWorker(NativeDBOWorker):
 def init_worker_extension(self):
  verify();p=self.vllm_config.parallel_config
  require(p.worker_extension_cls==WORKER,'Exact fresh ragged child identity')
  p.worker_extension_cls='nativedbo.worker.NativeDBOWorker'
  try:super().init_worker_extension()
  finally:p.worker_extension_cls=WORKER
  self._ragged=runtime.install(self)
  print('[native-ragged] '+json.dumps(dict(self._ragged,package_manifest=sha(PACKAGE/'manifest.json'))),flush=True)
 def task4_native_dbo_status(self,directory=None):
  value=super().task4_native_dbo_status(None);value['ragged']=runtime.status()
  if directory is not None:
   p=Path(directory).resolve();base=PACKAGE.parents[2]/'results'/value['generation'];require(p.parent==base and p.name.startswith('dbo-status-'),'Own fresh ragged status')
   p.mkdir(exist_ok=True)
   with(p/('rank'+str(value['rank'])+'.json')).open('x')as f:json.dump(value,f,indent=2)
  return value
