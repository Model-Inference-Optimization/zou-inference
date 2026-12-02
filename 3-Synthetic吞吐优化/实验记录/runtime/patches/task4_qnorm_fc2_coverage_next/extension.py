"""Inactive fresh-worker composition; no live or captured-graph mutation."""
import json,os,sys
from task4_fc2_serving_next.extension import FC2CoverageWorkerExtension
class QnormFC2CoverageWorkerExtension(FC2CoverageWorkerExtension):
    def init_worker_extension(self):
        if os.environ.get("TASK4_QNORM_FC2_COVERAGE_NEXT")!="1":
            raise RuntimeError("Explicit Qnorm/FC2 coverage composition opt-in required")
        super().init_worker_extension()
        from task4_qnorm_inplace_20261121.integration import install
        state=install()
        print("[task4-qnorm-fc2-coverage] "+json.dumps(dict(state,pid=os.getpid(),data_parallel_rank=self.vllm_config.parallel_config.data_parallel_rank)),file=sys.stderr,flush=True)
    def task4_qnorm_inplace_status(self):
        from task4_qnorm_inplace_20261121.integration import status
        return dict(status(),pid=os.getpid(),data_parallel_rank=self.vllm_config.parallel_config.data_parallel_rank)
