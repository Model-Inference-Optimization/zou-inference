"""Preserve the loaded FP8 AgRs kernel and shrink its captured grid."""

from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import sys

from task4_indexer_cap_worker.extension import IndexerCallCapWorkerExtension


ENV = "TASK4_FP8_DECODE_MAC"
SOURCE_ROOT = Path(__file__).resolve().parent.parent / "agrs_fp8_research"
FP8_SOURCE_SHA256 = "fb716ca1bdf366b8e8501344e2b20bea4e8ea424544957240e1a421d98d476b9"
PARENT_MAC = 376
SHAPE = (64, 80, 4096, 2048, 6)
MARKER = "[task4-fp8-decode-mac] "


def wrap_kernel(resolve, is_capturing, *, cap, report):
    seen = set()

    @wraps(resolve)
    def wrapped(E, m, k, n, num_topk, max_rows, **kwargs):
        compiled, mac = resolve(E, m, k, n, num_topk, max_rows, **kwargs)
        if ((E, m, k, n, num_topk) != SHAPE
                or kwargs.get("activation") != "silu"
                or kwargs.get("quant_mode") != "w4a8_mx"
                or not kwargs.get("w4a8_repacked")
                or kwargs.get("w4a8_n64_repacked")
                or kwargs.get("deterministic_output")
                or kwargs.get("direct_routing")
                or kwargs.get("external_route_plan")
                or kwargs.get("trellis_bits") != 0
                or kwargs.get("planned_num_tokens") != m
                or kwargs.get("planned_tile_m") not in (16, 32)
                or not is_capturing()):
            return compiled, mac
        selected = min(mac, cap) if mac == PARENT_MAC else mac
        tile = kwargs["planned_tile_m"]
        dtype = str(kwargs["topk_ids_dtype"])
        key = (tile, dtype, mac)
        if key not in seen:
            seen.add(key)
            report({
                "event": "capture", "shape": SHAPE, "routed_rows": m * num_topk,
                "planned_tile_m": tile, "ids_dtype": dtype, "parent_ctas": mac,
                "selected_ctas": selected, "applied": selected < mac,
            })
        return compiled, selected

    return wrapped


class FP8DecodeMACWorkerExtension(IndexerCallCapWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        if ENV not in os.environ:
            return
        cap = int(os.environ[ENV])
        # The parent trace has two resident blocks on each of 188 SMs.
        if not 188 <= cap < PARENT_MAC:
            raise ValueError(f"{ENV} must be between 188 and 375 CTAs")
        parallel = self.vllm_config.parallel_config
        spec = self.vllm_config.speculative_config
        if ((parallel.tensor_parallel_size, parallel.data_parallel_size,
             parallel.pipeline_parallel_size) != (1, 4, 1)
                or not parallel.enable_expert_parallel
                or spec is None or spec.method != "dspark"
                or spec.num_speculative_tokens != 4):
            raise RuntimeError("FP8 decode grid experiment requires TP1 DP4 EP4 and DSpark K4")

        import torch
        import task3_fp8_impl

        source = Path(task3_fp8_impl.__file__).resolve()
        resolve = task3_fp8_impl._get_dynamic_kernel
        if (source != SOURCE_ROOT / "task3_fp8_impl.py"
                or Path(resolve.__code__.co_filename).resolve() != source
                or hashlib.sha256(source.read_bytes()).hexdigest() != FP8_SOURCE_SHA256
                or hasattr(resolve, "__wrapped__")):
            raise RuntimeError("Unexpected FP8 AgRs kernel resolver")

        worker = {
            "pid": os.getpid(), "rank": parallel.data_parallel_rank,
            "generation": os.environ["TASK4_LAUNCH_GENERATION"], "cap_ctas": cap,
        }

        def report(payload):
            print(MARKER + json.dumps({**worker, **payload}, sort_keys=True),
                  file=sys.stderr, flush=True)

        task3_fp8_impl._get_dynamic_kernel = wrap_kernel(
            resolve, torch.cuda.is_current_stream_capturing, cap=cap, report=report,
        )
        report({"event": "installed", "source_sha256": FP8_SOURCE_SHA256})
