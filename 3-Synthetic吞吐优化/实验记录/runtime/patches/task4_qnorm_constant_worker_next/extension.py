"""Fresh worker entry for constant-N Qnorm specialization only."""
import json,os,sys
from task4_operator_next.extension import OperatorWorkerExtension
class ConstantNQnormWorkerExtension(OperatorWorkerExtension):
    def init_worker_extension(self):
        if os.environ.get("TASK4_QNORM_CONSTANT_N")!="1":
            raise RuntimeError("Explicit constant-N Qnorm opt-in required")
        super().init_worker_extension()
        from task4_qnorm_inplace_next.integration import install
        state=install()
        print("[task4-qnorm-inplace] "+json.dumps(dict(state,pid=os.getpid(),data_parallel_rank=self.vllm_config.parallel_config.data_parallel_rank)),file=sys.stderr,flush=True)
    def task4_qnorm_inplace_status(self):
        from task4_qnorm_inplace_next.integration import status
        return dict(status(),pid=os.getpid(),data_parallel_rank=self.vllm_config.parallel_config.data_parallel_rank)
