"""Narrow fresh-worker composition above the selected K4 packet stack."""
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension

class C64PacketGridWorkerExtension(BalancedK4PacketWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        from .runtime import install
        self._syn_c64_packet_grid = install(self)
    def syn_c64_packet_grid_status(self):
        from .runtime import status
        return status()
