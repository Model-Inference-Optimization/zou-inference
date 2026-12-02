from canonical.worker import CanonicalTopKWorker
from . import runtime


class StableCutoffWorker(CanonicalTopKWorker):
    def init_worker_extension(self):
        p=self.vllm_config.parallel_config
        if p.worker_extension_cls!='stablesel.worker.StableCutoffWorker':raise RuntimeError('Explicit stable diagnostic worker only')
        p.worker_extension_cls='canonical.worker.CanonicalTopKWorker'
        try:super().init_worker_extension()
        finally:p.worker_extension_cls='stablesel.worker.StableCutoffWorker'
        runtime.install(self)

    def task4_stable_cutoff_status(self,directory=None):return runtime.export_status(directory)
    def task4_stable_cutoff_begin_validation(self):return runtime.begin_validation()
