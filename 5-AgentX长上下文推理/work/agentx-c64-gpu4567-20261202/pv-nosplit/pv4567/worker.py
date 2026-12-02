"""Original nativePV loader before exact no-split/tiled parent once."""
import json,os,sys
from pathlib import Path
from raggedoff.worker import PrefillNoRaggedWorker
from pvchild import runtime
class NativePVNoSplitWorker(PrefillNoRaggedWorker):
 def init_worker_extension(self):
  p=self.vllm_config.parallel_config
  if os.environ.get('TASK4_NO_SPLIT')!='1'or p.worker_extension_cls!='pv4567.worker.NativePVNoSplitWorker':raise RuntimeError('Exact honest no-split PV worker')
  if Path(runtime.__file__).resolve()!=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130/ep-native-pv-v1/pvchild/runtime.py'):raise RuntimeError('Exact original PV runtime namespace')
  self._pv4567=runtime.install(self)
  p.worker_extension_cls='raggedoff.worker.PrefillNoRaggedWorker'
  try:super().init_worker_extension()
  finally:p.worker_extension_cls='pv4567.worker.NativePVNoSplitWorker'
  print('[native-pv-nosplit] '+json.dumps(runtime.status()),flush=True)
 def task4_attention_native_status(self):return runtime.status()
 def task4_native_dbo_status(self,directory=None):
  value=super().task4_native_dbo_status(None);value['native_pv']=runtime.status()
  hook=sys.modules.get('_task4_exact_parent_no_split')
  if hook is None or hook._STATE is None:raise RuntimeError('Actual exact parent no-split hook required')
  value['no_split']=dict(hook._STATE)
  if directory is not None:
   p=Path(directory).resolve();base=Path('/home/zoujiarui/aiinfra/task4/results')/value['generation']
   if p.parent!=base or not p.name.startswith('dbo-status-'):raise RuntimeError('Own PV no-split status')
   p.mkdir(exist_ok=True)
   with(p/('rank'+str(value['rank'])+'.json')).open('x')as f:json.dump(value,f,indent=2)
  return value
