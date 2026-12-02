from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
class ContextGateOnlyWorkerExtension(BalancedK4PacketWorkerExtension):
 def init_worker_extension(self):
  from .runtime import check_source_pins,status
  check_source_pins();assert not status()['installed']
  super().init_worker_extension()
 def context_projection_gate(self,generations=2):
  from .gpu_gate import run
  return run(self,generations=generations)
 def describe_context_cache(self):
  from .describe import describe
  return describe(self)
