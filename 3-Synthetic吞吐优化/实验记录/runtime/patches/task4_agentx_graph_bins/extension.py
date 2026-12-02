"""Add AgentX target CUDA Graph sizes in fresh Task4 workers."""

from functools import wraps
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

from balanced_k4_20261115.overlay import eligible
from balanced_k4_packet_20261115.policy import selected_rows
from task4_indexer_cap_worker.extension import IndexerCallCapWorkerExtension


EXTRA_LOCAL_TOKENS = frozenset((105, 110, 115, 120, 125))
NATIVE_CONFIG_SHA256 = "cbf7bf7715a95bc927082b025b0bb5a0b0bfcc1d23719287542ad0cb08f031b8"
MARKER = "[task4-agentx-graph-bins] "


def with_extra_sizes(original, worker_config, report):
    @wraps(original)
    def capture_sizes(config, decode_query_len):
        native_sizes = original(config, decode_query_len)
        if config is not worker_config or decode_query_len != 5:
            return native_sizes
        if (not {96, 112, 128, 160}.issubset(native_sizes)
                or max(native_sizes) != 160 or EXTRA_LOCAL_TOKENS.intersection(native_sizes)):
            raise RuntimeError("Unexpected native AgentX target graph catalogue")
        sizes = sorted(set(native_sizes) | EXTRA_LOCAL_TOKENS)
        report({"event": "catalogue", "native_local_tokens": native_sizes, "local_tokens": sizes})
        return sizes

    return capture_sizes


class AgentXGraphBinsWorkerExtension(IndexerCallCapWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        from vllm.config import CUDAGraphMode, VllmConfig

        config = self.vllm_config
        parallel = config.parallel_config
        compilation = config.compilation_config
        if (not eligible(config) or config is not self.model_runner.vllm_config
                or self.model_runner.cudagraph_manager is not None
                or compilation.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
                or compilation.max_decode_cudagraph_capture_tokens != 160
                or parallel.dbo_decode_token_threshold != 256):
            raise RuntimeError("AgentX graph bins require the pinned Task4 K4 target configuration")

        global_rows = {parallel.data_parallel_size * size for size in EXTRA_LOCAL_TOKENS}
        if not global_rows.issubset(selected_rows()):
            raise RuntimeError("AgentX graph bins require packet transport for all added sizes")

        original = VllmConfig.get_varlen_decode_cudagraph_token_sizes
        source = Path(inspect.getfile(VllmConfig)).resolve()
        if (Path(original.__code__.co_filename).resolve() != source
                or hashlib.sha256(source.read_bytes()).hexdigest() != NATIVE_CONFIG_SHA256
                or hasattr(original, "__wrapped__")):
            raise RuntimeError("Unexpected vLLM target graph size generator")

        identity = {
            "pid": os.getpid(),
            "rank": parallel.data_parallel_rank,
            "generation": os.environ["TASK4_LAUNCH_GENERATION"],
        }

        def report(payload):
            print(MARKER + json.dumps({**identity, **payload}, sort_keys=True),
                  file=sys.stderr, flush=True)

        VllmConfig.get_varlen_decode_cudagraph_token_sizes = with_extra_sizes(original, config, report)
        report({"event": "installed", "extra_local_tokens": sorted(EXTRA_LOCAL_TOKENS),
                "packet_global_rows": sorted(global_rows)})
