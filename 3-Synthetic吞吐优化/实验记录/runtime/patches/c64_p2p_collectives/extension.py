import json,sys
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
class P2PWorkerExtension(BalancedK4PacketWorkerExtension):
 def init_worker_extension(self):
  super().init_worker_extension()
  from .runtime import install
  self._c64_p2p=install(self)
  print('[c64-p2p] '+json.dumps(self._c64_p2p),file=sys.stderr,flush=True)
 def c64_p2p_audit(self,enabled):
  from .runtime import set_audit
  return set_audit(enabled)
 def c64_p2p_results(self):
  from .runtime import audit_results
  return audit_results()
 def task3_execution_pipeline_status(self):
  result=super().task3_execution_pipeline_status()
  from .runtime import status
  result['p2p_rs']=status();return result
