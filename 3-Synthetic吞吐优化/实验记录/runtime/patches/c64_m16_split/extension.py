"""Install only after selected K4 packet extension initialized, before load."""
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
import json,sys
class M16SplitWorkerExtension(BalancedK4PacketWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        from .integration import install
        self._c64_m16_split=install(self)
        print('[syn-c64-m16-split] '+json.dumps(self._c64_m16_split),file=sys.stderr,flush=True)
    def task3_execution_pipeline_status(self):
        result=super().task3_execution_pipeline_status()
        from .integration import status
        result['m16_split']=status()
        return result
