"""Candidate012-compatible fresh-worker composition. No automatic activation."""
import json,os,sys
from task4_fc1_schedule.extension import FC1ScheduleWorkerExtension
class PacketVectorWorkerExtension(FC1ScheduleWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        from .integration import install
        self._task4_packet_vector=install(self)
        print("[task4-packet-vector] "+json.dumps({**self._task4_packet_vector,"pid":os.getpid(),
          "data_parallel_rank":getattr(self.vllm_config.parallel_config,"data_parallel_rank",None)},sort_keys=True),file=sys.stderr,flush=True)
    def task4_packet_vector_status(self):
        from .integration import status
        return {**status(),"pid":os.getpid()}
