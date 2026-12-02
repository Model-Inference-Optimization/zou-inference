from uniform_k4_dbo.extension import UniformK4WorkerExtension
class UniformGateWorkerExtension(UniformK4WorkerExtension):
 def init_worker_extension(self):
  super().init_worker_extension()
  from .runtime import install
  install(self)
 def syn_uniform_tensor_gate_arm(self,label):
  from .runtime import arm
  return arm(label)
 def syn_uniform_tensor_gate_status(self):
  from .runtime import public
  return public()
