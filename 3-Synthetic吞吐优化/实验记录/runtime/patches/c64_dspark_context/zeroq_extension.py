"""ZeroQ-qualified parent plus context RPC; compaction stays OFF."""
from c64_zeroq.extension import ZeroQWorkerExtension

class ZeroQContextGateWorkerExtension(ZeroQWorkerExtension):
    def init_worker_extension(self):
        from .runtime import check_source_pins,status
        self._c64_context_pins=check_source_pins()
        if status()['installed']:raise RuntimeError('Qualification worker keeps context compaction OFF')
        super().init_worker_extension()
    def context_projection_gate(self,generations=2):
        from .gpu_gate import run
        return run(self,generations=generations)
    def dspark_context_status(self):
        from .runtime import status
        from c64_zeroq.dedicated_runtime import status as zeroq_status
        return dict(status(),source_pins=self._c64_context_pins,zeroq=zeroq_status())

    def describe_context_cache(self):
        from .describe import describe_context_cache
        return describe_context_cache(self)
