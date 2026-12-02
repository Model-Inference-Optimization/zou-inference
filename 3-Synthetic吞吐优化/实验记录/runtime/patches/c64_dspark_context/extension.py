"""Qualification worker: candidate stays OFF until explicit parent activation."""
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension

class DSparkContextGateWorkerExtension(BalancedK4PacketWorkerExtension):
    def init_worker_extension(self):
        from .runtime import check_source_pins,status
        self._c64_context_pins=check_source_pins()
        if status()['installed']:raise RuntimeError('Qualification worker must keep candidate off')
        super().init_worker_extension()
    def context_projection_gate(self,generations=2):
        from .gpu_gate import run
        return run(self,generations=generations)
    def dspark_context_status(self):
        from .runtime import status
        return dict(status(),source_pins=self._c64_context_pins)

    def describe_context_cache(self):
        from .describe import describe_context_cache
        return describe_context_cache(self)
