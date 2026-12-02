from pathlib import Path
import hashlib,json,sys
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
class SplitKTransposeWorkerExtension(BalancedK4PacketWorkerExtension):
    def init_worker_extension(self):
        here=Path(__file__).resolve().parent
        pin=json.loads((here/'integration-manifest.json').read_text())
        header=Path(pin['private_root'])/'include/deep_gemm/impls/sm120_split_k_reduce.cuh'
        if hashlib.sha256(header.read_bytes()).hexdigest()!=pin['candidate_sha256']:
            raise RuntimeError('Split-K transpose source drift')
        import vllm.third_party.deep_gemm as dg
        dg._C.init(pin['private_root'])
        self._task3_splitk_transpose=pin
        super().init_worker_extension()
        print('[task3-splitk-transpose] '+json.dumps(pin),file=sys.stderr,flush=True)
    def task3_execution_pipeline_status(self):
        result=super().task3_execution_pipeline_status()
        result['splitk_transpose']=self._task3_splitk_transpose
        return result
