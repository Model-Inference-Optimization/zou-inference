"""Fresh-worker-only cap256 screen; preserve Qnorm, reserve and operator chain."""
import importlib
import json
import os
import sys
from task4_qnorm_inplace_20261121.extension import QnormInplaceWorkerExtension
from task4_indexer_call_cap import indexer_call_cap as cap
from task4_transient_reserve_next.reserve import install as install_reserve

class Cap256ReserveWorkerExtension(QnormInplaceWorkerExtension):
    def init_worker_extension(self):
        if os.environ.get("TASK4_INDEXER_CAP256_SCREEN") != "1":
            raise RuntimeError("Explicit cap256 screen opt-in required")
        if os.environ.get("TASK4_INDEXER_CAP128") is not None:
            raise RuntimeError("Do not compose actual128 with cap256 screen")
        super().init_worker_extension()
        self._cap256_screen_status()
        state = install_reserve()
        if state.get("active") is not True or state.get("extra_reserve_bytes") != 2 * 1024**3:
            raise RuntimeError("Inherited exact2GiB reserve did not activate")
        print("[task4-cap256-reserve2g-screen] " + json.dumps(self._cap256_screen_status(), sort_keys=True), file=sys.stderr, flush=True)

    def _cap256_screen_status(self):
        state = cap.install()
        if cap.CAP_BYTES != 256 * 1024**2 or state.get("active") is not True or state.get("cap_bytes") != 256 * 1024**2:
            raise RuntimeError("Original cap256 installer is not active")
        refs = []
        for name in cap.SOURCE_PINS:
            module = importlib.import_module(name)
            cap.verify_source_pin(module, cap.SOURCE_PINS[name])
            refs.append(module.dense_logits_rows)
            for width in (1025, 81920, 131071, 327680):
                for budget in (64, 128, 256, 512):
                    rows = module.dense_logits_rows(width, budget * 1024**2)
                    if rows != cap.capped_rows(width, budget * 1024**2):
                        raise RuntimeError("Live original256 row contract differs")
        if refs[0] is not refs[1]:
            raise RuntimeError("Indexer cap references differ")
        return dict(active=True, effective_cap_bytes=cap.CAP_BYTES, profiling_logits_mb=512,
                    installer=state, source_pins=cap.SOURCE_PINS, pid=os.getpid(),
                    data_parallel_rank=self.vllm_config.parallel_config.data_parallel_rank,
                    launch_generation=os.environ.get("TASK4_LAUNCH_GENERATION"),
                    reserve_extra_bytes=2 * 1024**3, screen_only=True)

    def task4_indexer_call_cap_status(self):
        return self._cap256_screen_status()

    def task4_transient_reserve_status(self):
        state = install_reserve()
        return dict(state, pid=os.getpid(), data_parallel_rank=self.vllm_config.parallel_config.data_parallel_rank)
