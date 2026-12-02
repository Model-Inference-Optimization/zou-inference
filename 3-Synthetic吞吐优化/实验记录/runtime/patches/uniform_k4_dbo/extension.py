from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
class UniformK4WorkerExtension(BalancedK4PacketWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        from .runtime import install
        import json,sys
        print("[syn-uniform-k4-install] "+json.dumps(install(self)),file=sys.stderr,flush=True)
    def task3_uniform_k4_status(self):
        from .runtime import status
        return status()
    def task3_uniform_k4_diagnostic_enabled(self,enabled):
        from .runtime import set_diagnostic_enabled
        return set_diagnostic_enabled(enabled)
