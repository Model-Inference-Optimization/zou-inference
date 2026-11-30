"""Complete inherited hooks, followed by explicit true128 override."""
import json, os, sys
from task4_qnorm_inplace_20261121.extension import QnormInplaceWorkerExtension
from . import indexer_call_cap as cap

class Cap128WorkerExtension(QnormInplaceWorkerExtension):
    def init_worker_extension(self):
        if os.environ.get("TASK4_INDEXER_CAP128") != "1":
            raise RuntimeError("Explicit TASK4_INDEXER_CAP128=1 required")
        super().init_worker_extension()
        parent = super().task4_indexer_call_cap_status()
        if parent.get("installer", {}).get("cap_bytes") != 256 * 1024**2:
            raise RuntimeError("Expected complete inherited256 cap chain")
        state = cap.install()
        if not state.get("active") or state.get("cap_bytes") != 128 * 1024**2:
            raise RuntimeError("True128 installer did not activate")
        parallel = self.vllm_config.parallel_config
        self._task4_cap128 = dict(
            active=True, pid=os.getpid(), rank=getattr(self,"rank",None),
            local_rank=getattr(self,"local_rank",None),
            data_parallel_rank=getattr(parallel,"data_parallel_rank",None),
            data_parallel_index=getattr(parallel,"data_parallel_index",None),
            launch_generation=os.environ.get("TASK4_LAUNCH_GENERATION"),
            profiling_logits_mb=512, source_pins=cap.SOURCE_PINS,
            existing_parent_hook_completed=True, parent_cap_bytes=256 * 1024**2,
            effective_cap_bytes=128 * 1024**2, installer=state)
        self.task4_indexer_call_cap_status()
        print("[task4-indexer-cap128] "+json.dumps(self._task4_cap128,sort_keys=True),
              file=sys.stderr,flush=True)

    def task4_indexer_call_cap_status(self):
        state=cap.install()
        if not state.get("active") or state.get("cap_bytes")!=128*1024**2:
            raise RuntimeError("Effective128 cap no longer active")
        import importlib
        for name in cap.SOURCE_PINS:
            module=importlib.import_module(name)
            for width in (131071,327680):
                rows=module.dense_logits_rows(width)
                cols=cap.aligned_key_columns(width)
                padded=(rows+1)//2*2
                if padded*cols*4>128*1024**2 or rows!=cap.capped_rows(width):
                    raise RuntimeError("Runtime128 row bound failed")
        return dict(self._task4_cap128)

    def task4_indexer_cap128_status(self):
        return self.task4_indexer_call_cap_status()
