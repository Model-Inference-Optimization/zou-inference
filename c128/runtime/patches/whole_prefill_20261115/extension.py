import json,sys
from reuse_fusion_20261114.extension import Task3ReuseFusionWorkerExtension
class WholePrefillWorkerExtension(Task3ReuseFusionWorkerExtension):
    def init_worker_extension(self):
        from .capacity import install
        state=install()
        super().init_worker_extension()
        print("[task3-whole-prefill-worker] "+json.dumps(state),file=sys.stderr,flush=True)
