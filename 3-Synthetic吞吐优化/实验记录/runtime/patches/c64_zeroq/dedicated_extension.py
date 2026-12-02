import json,sys
from pathlib import Path
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
class DedicatedKVWorkerExtension(BalancedK4PacketWorkerExtension):
 def init_worker_extension(self):
  gate=Path(__file__).resolve().parents[3]/'results/zeroq-packed-gate-002'
  records=[json.loads((gate/f'rank{r}-summary.json').read_text()) for r in range(4)]
  assert all(x['passed'] and x['physical_gpu']==r and len(x['records'])==8 for r,x in enumerate(records))
  from .dedicated_runtime import install
  self._c64_zeroq=install()
  super().init_worker_extension()
  print('[c64-dedicated-kv] '+json.dumps(self._c64_zeroq),file=sys.stderr,flush=True)
 def task3_execution_pipeline_status(self):
  result=super().task3_execution_pipeline_status()
  from .dedicated_runtime import status
  result['zeroq']=status()
  return result

 def context_projection_gate(self,generations=2):
  from c64_dspark_context.gpu_gate import run
  return run(self,generations=generations)
