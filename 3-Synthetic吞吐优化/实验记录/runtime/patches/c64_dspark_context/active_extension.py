"""Fresh non-ZeroQ worker, admitted private gate; full-model canary still required."""
import os,json,sys
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension

class ContextActiveWorkerExtension(BalancedK4PacketWorkerExtension):
    def init_worker_extension(self):
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3':raise RuntimeError('Only owned GPU0-3')
        from .activation import validate
        from . import runtime
        self._context_admission=validate()
        if runtime.status()['installed']:raise RuntimeError('Context patch stacking refused')
        # WorkerWrapperBase.init_device calls this before model loading/capture.
        # Parent extension installs baseline packet math only. Context wrapper
        # skips all dummy/profile capture preparation and applies on real FULL.
        self._context_install=runtime.install()
        super().init_worker_extension()
        print('[context-active] '+json.dumps(self._context_admission),file=sys.stderr,flush=True)
    def dspark_context_status(self):
        from .runtime import status
        return dict(status(),admission=self._context_admission,install=self._context_install,
                    physical_gpu=self.model_runner.speculator.hidden_states.device.index)
    def task3_execution_pipeline_status(self):
        result=super().task3_execution_pipeline_status()
        result['context_compaction']=self.dspark_context_status()
        return result
