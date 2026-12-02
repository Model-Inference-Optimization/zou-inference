"""Fresh child of explicitly pinned corrected DBO parent; no guessed base."""
from hashlib import sha256
import importlib,json,os
from pathlib import Path
from . import runtime

ROOT=Path(__file__).resolve().parents[1]
WORKER='moestream.worker.MoEStreamWorker'


def parent():
    value=json.loads(os.environ['TASK4_MOE_PARENT'])
    root=Path(value['package']);require=root/'manifest.json'
    if runtime.digest(require)!=value['manifest_sha256']:raise RuntimeError('Actual completed corrected parent manifest required')
    for rel,want in json.loads(require.read_text())['files'].items():
        p=root/rel
        if p.is_symlink()or runtime.digest(p)!=want:raise RuntimeError('Corrected parent source drift '+rel)
    module,name=value['worker'].rsplit('.',1);base=getattr(importlib.import_module(module),name)
    return value,base


PARENT,BASE=parent()


class MoEStreamWorker(BASE):
    def init_worker_extension(self):
        p=self.vllm_config.parallel_config
        if p.worker_extension_cls!=WORKER:raise RuntimeError('Exact fresh MoE stream child identity')
        p.worker_extension_cls=PARENT['worker']
        try:super().init_worker_extension()
        finally:p.worker_extension_cls=WORKER
        self._task4_moe_stream=runtime.install(self,os.environ['TASK4_MOE_ADMISSION_RECEIPT'],os.environ['TASK4_MOE_ADMISSION_SHA256'],parent_contract=json.loads(os.environ['TASK4_MOE_PARENT_CONTRACT']))
    def task4_moe_stream_status(self):return runtime.status()
