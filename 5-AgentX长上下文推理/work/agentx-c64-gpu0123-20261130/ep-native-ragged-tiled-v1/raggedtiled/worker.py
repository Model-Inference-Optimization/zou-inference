"""One native parent init, tiled before selectors, ragged after aligned staging."""
import json
import os
from pathlib import Path
from nativedbo.worker import NativeDBOWorker
from raggeddbo import runtime as ragged
from tileddecode import runtime as tiled
from .contracts import PACKAGE, RESULTS, WORKER, verify, sha, require


class RaggedTiledWorker(NativeDBOWorker):
    def init_worker_extension(self):
        verify()
        parallel = self.vllm_config.parallel_config
        require(parallel.worker_extension_cls == WORKER, 'Exact fresh combined child identity')
        tiled.install_before_parent(self)
        parallel.worker_extension_cls = 'nativedbo.worker.NativeDBOWorker'
        try:
            super().init_worker_extension()
        finally:
            parallel.worker_extension_cls = WORKER
        self._ragged = ragged.install(self)
        print('[native-ragged-tiled] ' + json.dumps(dict(
            active=True, rank=parallel.data_parallel_rank,
            generation=os.environ['TASK4_LAUNCH_GENERATION'],
            package_manifest=sha(PACKAGE / 'manifest.json'),
            formal_eligible=False)), flush=True)

    def task4_native_dbo_begin_validation(self):
        parent = super().task4_native_dbo_begin_validation()
        child = tiled.begin_validation()
        return dict(parent=parent, tiled=child)

    def task4_native_dbo_status(self, directory=None):
        result = super().task4_native_dbo_status(None)
        result['ragged'] = ragged.status()
        result['tiled_decode'] = tiled.status()
        if directory is not None:
            path = Path(directory).resolve()
            require(path.parent == RESULTS / result['generation'] and path.name.startswith('dbo-status-'),
                    'Own fresh combined status directory')
            path.mkdir(exist_ok=True)
            with (path / ('rank' + str(result['rank']) + '.json')).open('x') as stream:
                json.dump(result, stream, indent=2)
        return result
