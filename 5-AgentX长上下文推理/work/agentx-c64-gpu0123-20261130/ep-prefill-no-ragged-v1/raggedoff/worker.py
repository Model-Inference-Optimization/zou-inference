"""Original native parent once; decode then prefill selectors; ragged afterward."""
import json,os
from pathlib import Path
from nativedbo.worker import NativeDBOWorker
from raggeddbo import runtime as ragged
from tileddecode import runtime as decode
from prefilltiled import runtime as prefill
from .contracts import PACKAGE,RESULTS,WORKER,verify,sha,require
class PrefillNoRaggedWorker(NativeDBOWorker):
 def init_worker_extension(self):
  verify();p=self.vllm_config.parallel_config;require(p.worker_extension_cls==WORKER,'Exact fresh prefill child identity')
  decode.install_before_parent(self);prefill.install_after_decode(self)
  p.worker_extension_cls='nativedbo.worker.NativeDBOWorker'
  try:super().init_worker_extension()
  finally:p.worker_extension_cls=WORKER
  print('[native-prefill-tiled] '+json.dumps(dict(active=True,rank=p.data_parallel_rank,generation=os.environ['TASK4_LAUNCH_GENERATION'],package_manifest=sha(PACKAGE/'manifest.json'))),flush=True)
 def task4_native_dbo_begin_validation(self):
  return dict(parent=super().task4_native_dbo_begin_validation(),tiled=decode.begin_validation(),prefill=prefill.begin_validation())
 def task4_native_dbo_status(self,directory=None):
  value=super().task4_native_dbo_status(None);value.update(ragged=dict(active=False,reason="disabled_by_explicit_ablation"),tiled_decode=decode.status(),tiled_prefill=prefill.status())
  if directory is not None:
   p=Path(directory).resolve();require(p.parent==RESULTS/value['generation']and p.name.startswith('dbo-status-'),'Own fresh prefill status');p.mkdir(exist_ok=True)
   with(p/('rank'+str(value['rank'])+'.json')).open('x')as f:json.dump(value,f,indent=2)
  return value
