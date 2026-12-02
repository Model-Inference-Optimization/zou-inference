import json,sys
from pathlib import Path
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
class ZeroQWorkerExtension(BalancedK4PacketWorkerExtension):
 def init_worker_extension(self):
  gate=Path(__file__).resolve().parents[3]/'results/zeroq-gate-001'
  records=[json.loads((gate/f'rank{r}-summary.json').read_text()) for r in range(4)]
  assert all(x['passed'] and x['physical_gpu']==r and len(x['records'])==16 for r,x in enumerate(records))
  from .runtime import install
  self._c64_zeroq=install()
  super().init_worker_extension()
  print('[c64-zeroq] '+json.dumps(self._c64_zeroq),file=sys.stderr,flush=True)
 def task3_execution_pipeline_status(self):
  result=super().task3_execution_pipeline_status()
  from .runtime import status
  result['zeroq']=status()
  return result
