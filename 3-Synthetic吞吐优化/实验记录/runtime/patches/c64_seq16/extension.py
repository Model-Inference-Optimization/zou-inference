from .profile import install
install()
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
class Seq16WorkerExtension(BalancedK4PacketWorkerExtension):
 def init_worker_extension(self):
  assert self.vllm_config.scheduler_config.max_num_seqs==16
  super().init_worker_extension()
 def syn_seq16_status(self):
  r=self.model_runner
  return {"seq_limit":self.vllm_config.scheduler_config.max_num_seqs,"model_len":self.vllm_config.model_config.max_model_len,"budget":self.vllm_config.scheduler_config.max_num_batched_tokens,"graph_req_cap":r.cudagraph_manager.max_num_reqs,"varlen":r.cudagraph_manager.varlen_decode}
