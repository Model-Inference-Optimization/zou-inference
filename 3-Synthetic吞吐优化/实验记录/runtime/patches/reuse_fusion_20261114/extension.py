"""Fresh-worker composition: phase execution + right-sized gathers + aux fusion."""
import json,sys
from phase_execution_20261114.extension import Task3PhaseExecutionWorkerExtension
class Task3ReuseFusionWorkerExtension(Task3PhaseExecutionWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        from gather_capacity_20261114.overlay import install as install_pool
        from mhc_aux_fusion_20261114.overlay import install as install_mhc
        print('[task3-reuse-fusion] '+json.dumps({'gather':install_pool(max_cached_bytes=1024**3),'mhc':install_mhc(min_rows=256)}),file=sys.stderr,flush=True)
    def task3_execution_pipeline_status(self):
        s=super().task3_execution_pipeline_status()
        from gather_capacity_20261114.overlay import status as pool_status
        from mhc_aux_fusion_20261114.overlay import status as mhc_status
        s['gather_capacity']=pool_status();s['mhc_aux_fusion']=mhc_status()
        return s
