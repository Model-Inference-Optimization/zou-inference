"""Candidate006 composition: install call cap before existing K4 worker hooks."""
import json
import os
import sys

from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension


class IndexerCallCapWorkerExtension(BalancedK4PacketWorkerExtension):
    def init_worker_extension(self):
        if os.environ.get("TASK4_RUNTIME") != "1":
            raise RuntimeError("task4 indexer cap extension requires TASK4_RUNTIME=1")
        if os.environ.get("TASK4_INDEXER_CALL_CAP") != "1":
            raise RuntimeError("task4 indexer cap extension requires TASK4_INDEXER_CALL_CAP=1")
        from task4_indexer_call_cap import CAP_BYTES, SOURCE_PINS, install
        state = install()
        if state.get("active") is not True or state.get("cap_bytes") != CAP_BYTES:
            raise RuntimeError("task4 indexer call-cap installer did not activate")
        self._task4_indexer_call_cap = state
        super().init_worker_extension()
        parallel = self.vllm_config.parallel_config
        activation = {
            "active": True,
            "pid": os.getpid(),
            "rank": getattr(self, "rank", None),
            "local_rank": getattr(self, "local_rank", None),
            "data_parallel_rank": getattr(parallel, "data_parallel_rank", None),
            "data_parallel_index": getattr(parallel, "data_parallel_index", None),
            "launch_generation": os.environ.get("TASK4_LAUNCH_GENERATION"),
            "profiling_logits_mb": 512,
            "source_pins": SOURCE_PINS,
            "installer": state,
            "existing_parent_hook_completed": True,
        }
        self._task4_indexer_call_cap_activation = activation
        print("[task4-indexer-call-cap] " + json.dumps(activation, sort_keys=True),
              file=sys.stderr, flush=True)

    def task4_indexer_call_cap_status(self):
        return dict(self._task4_indexer_call_cap_activation)

