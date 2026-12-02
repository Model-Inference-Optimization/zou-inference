"""Qualify genuine8K service config before original worker composition."""
from .profile import install_profile_bindings,status
install_profile_bindings()
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
class ShortContextWorkerExtension(BalancedK4PacketWorkerExtension):
    def init_worker_extension(self):
        if self.vllm_config.model_config.max_model_len!=8192:
            raise RuntimeError('Genuine native8192 service config required')
        self._syn_short_context=install_profile_bindings()
        super().init_worker_extension()
        import json,sys
        print('[syn-short-context] '+json.dumps(status()),file=sys.stderr,flush=True)
    def syn_short_context_status(self):
        return status()
