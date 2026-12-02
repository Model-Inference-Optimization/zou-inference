from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
class Int8RSWorkerExtension(BalancedK4PacketWorkerExtension):
 def init_worker_extension(self):
  super().init_worker_extension()
  from .runtime import install
  self._int8_rs=install(self)
 def int8_rs_audit(self,label):
  from .runtime import audit
  return audit(label)
 def task3_execution_pipeline_status(self):
  r=super().task3_execution_pipeline_status()
  from .runtime import status
  r['int8_rs']=status();return r
