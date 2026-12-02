"""Fresh-worker only: alter mixed dispatch, retain every selected operator."""
import json,sys
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
class MixedUnsplitWorkerExtension(BalancedK4PacketWorkerExtension):
    def init_worker_extension(self):
        from .overlay import install
        self._syn_c64_mixed_unsplit=install(self)
        super().init_worker_extension()
        from vllm.v1.worker.gpu import dp_utils
        if not getattr(dp_utils.sync_cudagraph_and_dp_padding,'_syn_c64_mixed_unsplit',False):
            raise RuntimeError('mixed unsplit final binding absent')
        print('[syn-c64-mixed-unsplit] '+json.dumps(self._syn_c64_mixed_unsplit),file=sys.stderr,flush=True)
    def task3_execution_pipeline_status(self):
        result=super().task3_execution_pipeline_status()
        from .overlay import status
        result['mixed_unsplit']=status()
        return result
