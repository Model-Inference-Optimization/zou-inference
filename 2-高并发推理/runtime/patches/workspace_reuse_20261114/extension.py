"""Worker adapter; reusable installers may also be called by a combined worker."""
import json
import os
import sys
from structural_combo_20261114.extension import Task3StructuralComboWorkerExtension

def install_candidates():
    state = {}
    if os.environ.get('TASK3_REUSE_MOE_GATHER') == '1':
        from .moe_gather import install
        state['moe_gather'] = install(
            max_rows=int(os.environ.get('TASK3_REUSE_MOE_MAX_ROWS', '32768')),
            max_cached_bytes=int(os.environ.get('TASK3_REUSE_MOE_MAX_BYTES', str(1024**3))))
    return state

class Task3WorkspaceReuseWorkerExtension(Task3StructuralComboWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        print('[task3-workspace-reuse] ' + json.dumps(install_candidates()), file=sys.stderr, flush=True)
    def task3_workspace_reuse_status(self):
        from .moe_gather import status
        return status()
