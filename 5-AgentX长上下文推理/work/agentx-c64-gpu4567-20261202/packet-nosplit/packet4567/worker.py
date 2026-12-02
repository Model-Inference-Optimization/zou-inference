"""Current native no-ragged parent once, then source-FP8 admission before model."""
import json,os
from pathlib import Path
from raggedoff.worker import PrefillNoRaggedWorker
from . import dispatch
class Packet4567Worker(PrefillNoRaggedWorker):
 def init_worker_extension(self):
  if os.environ.get('TASK4_NO_SPLIT')!='1':raise RuntimeError('Explicit no-split candidate only')
  p=self.vllm_config.parallel_config
  if p.worker_extension_cls!='packet4567.worker.Packet4567Worker':raise RuntimeError('Exact fresh packet4567 identity')
  p.worker_extension_cls='raggedoff.worker.PrefillNoRaggedWorker'
  try:super().init_worker_extension()
  finally:p.worker_extension_cls='packet4567.worker.Packet4567Worker'
  from nativedbo import agrs
  self._packet4567=dispatch.install(self,agrs,os.environ['TASK4_PACKET_OPERATOR_GATE'])
  print('[packet4567] '+json.dumps(self._packet4567),flush=True)
 def task4_native_dbo_status(self,directory=None):
  value=super().task4_native_dbo_status(None);value['packet4567']=dispatch.status()
  import sys
  hook=sys.modules.get('_task4_exact_parent_no_split')
  if hook is None or hook._STATE is None:raise RuntimeError('Actual exact parent no-split hook required')
  value['no_split']=dict(hook._STATE)
  if directory is not None:
   p=Path(directory).resolve();base=Path('/home/zoujiarui/aiinfra/task4/results')/value['generation']
   if p.parent!=base or not p.name.startswith('dbo-status-'):raise RuntimeError('Own packet4567 status')
   p.mkdir(exist_ok=True)
   with(p/('rank'+str(value['rank'])+'.json')).open('x')as f:json.dump(value,f,indent=2)
  return value
 def task4_packet_dbo_status(self,directory=None):return self.task4_native_dbo_status(directory)
 def task4_packet_dbo_begin_validation(self):return self.task4_native_dbo_begin_validation()
