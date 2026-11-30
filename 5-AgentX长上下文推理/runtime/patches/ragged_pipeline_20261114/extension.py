from structural_combo_20261114.extension import Task3StructuralComboWorkerExtension
from . import overlay
import json,sys
class Task3RaggedPipelineWorkerExtension(Task3StructuralComboWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        print('[task3-ragged-pipeline] '+json.dumps(overlay.install(self)),file=sys.stderr,flush=True)
    def task3_ragged_pipeline_status(self):
        return overlay.status()
