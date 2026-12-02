from epdiag.worker import DeterministicEPProbeWorker
from . import install


class CanonicalTopKWorker(DeterministicEPProbeWorker):
    def init_worker_extension(self):
        p = self.vllm_config.parallel_config
        if p.worker_extension_cls != 'canonical.worker.CanonicalTopKWorker':
            raise RuntimeError('Exact fresh canonical extension required')
        p.worker_extension_cls = 'epdiag.worker.DeterministicEPProbeWorker'
        try:
            super().init_worker_extension()
        finally:
            p.worker_extension_cls = 'canonical.worker.CanonicalTopKWorker'
        install.install(self)

    def task4_canonical_topk_status(self):
        return install.status()
