"""Prebind exact K2 profile, then retain the selected parent worker chain."""
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
from .profile import install_profile_bindings,status

class K2ContextWorkerExtension(BalancedK4PacketWorkerExtension):
    def init_worker_extension(self):
        self._syn_k2_context = install_profile_bindings()
        super().init_worker_extension()
        import json,sys
        print("[syn-k2-context-profile] "+json.dumps(status()),file=sys.stderr,flush=True)
    def syn_k2_context_status(self):
        return status()
