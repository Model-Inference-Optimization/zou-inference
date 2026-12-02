"""Exact nativeDBO child; tiled decode install before parent selector binding."""
import json,os
from pathlib import Path
from nativedbo.worker import NativeDBOWorker
from .contracts import PACKAGE,verify,sha,require
from . import runtime
WORKER='tileddecode.worker.TiledDecodeWorker'


class TiledDecodeWorker(NativeDBOWorker):
    def init_worker_extension(self):
        verify();p=self.vllm_config.parallel_config
        require(p.worker_extension_cls==WORKER,'Exactfresh tiledDBOchild')
        runtime.install_before_parent(self)
        p.worker_extension_cls='nativedbo.worker.NativeDBOWorker'
        try:super().init_worker_extension()
        finally:p.worker_extension_cls=WORKER
        print('[nativedbo-tiled] '+json.dumps(dict(active=True,rank=p.data_parallel_rank,generation=os.environ['TASK4_LAUNCH_GENERATION'],package_manifest=sha(PACKAGE/'manifest.json'))),flush=True)
    def task4_native_dbo_begin_validation(self):
        parent=super().task4_native_dbo_begin_validation();child=runtime.begin_validation()
        return dict(parent=parent,tiled=child)
    def task4_native_dbo_status(self,directory=None):
        result=super().task4_native_dbo_status(None);result['tiled_decode']=runtime.status()
        if directory is not None:
            p=Path(directory).resolve();base=PACKAGE.parents[2]/'results'/result['generation'];require(p.parent==base and p.name.startswith('dbo-status-'),'Ownfresh tiledstatus')
            p.mkdir(exist_ok=True)
            with(p/('rank'+str(result['rank'])+'.json')).open('x')as f:json.dump(result,f,indent=2)
        return result
