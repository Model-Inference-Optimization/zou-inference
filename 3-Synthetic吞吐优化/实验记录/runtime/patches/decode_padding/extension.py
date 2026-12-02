import json,sys
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
class DecodePaddingWorkerExtension(BalancedK4PacketWorkerExtension):
    def init_worker_extension(self):
        from .observe import install
        info=install(self)
        super().init_worker_extension()
        from vllm.v1.worker.gpu import dp_utils
        if not getattr(dp_utils.sync_cudagraph_and_dp_padding,'_c64_padding_observed',False):raise RuntimeError('observer final binding absent')
        print('[c64-padding] '+json.dumps(info),file=sys.stderr,flush=True)
    def task3_execution_pipeline_status(self):
        result=super().task3_execution_pipeline_status()
        from .observe import status
        result['decode_padding']=status()
        return result
