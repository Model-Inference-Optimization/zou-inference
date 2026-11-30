import json,os,sys
from task4_operator_next.extension import OperatorWorkerExtension
class QnormInplaceWorkerExtension(OperatorWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        from .integration import install
        state=install()
        print("[task4-qnorm-inplace] "+json.dumps(dict(state,pid=os.getpid(),data_parallel_rank=self.vllm_config.parallel_config.data_parallel_rank)),file=sys.stderr,flush=True)
    def task4_qnorm_inplace_status(self):
        from .integration import status
        return dict(status(),pid=os.getpid(),data_parallel_rank=self.vllm_config.parallel_config.data_parallel_rank)
