"""Exact immutable stable-prefillV2 child with gated decode repair."""
from stablesel.worker import StableCutoffWorker
import decode_runtime


class StableDecodeWorker(StableCutoffWorker):
    def init_worker_extension(self):
        p=self.vllm_config.parallel_config
        if p.worker_extension_cls!='worker.StableDecodeWorker':raise RuntimeError('Fresh stabledecode worker')
        p.worker_extension_cls='stablesel.worker.StableCutoffWorker'
        try:super().init_worker_extension()
        finally:p.worker_extension_cls='worker.StableDecodeWorker'
        decode_runtime.install(self)

    def task4_stable_decode_status(self):return decode_runtime.status()
    def task4_stable_decode_begin_validation(self):return decode_runtime.begin_validation()
    def task4_stable_cutoff_status(self,directory=None):return super().task4_stable_cutoff_status(directory)
    def task4_stable_cutoff_begin_validation(self):return super().task4_stable_cutoff_begin_validation()
