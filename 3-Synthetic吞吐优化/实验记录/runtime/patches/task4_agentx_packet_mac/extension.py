"""Tune the resident CTA count of selected captured AgentX FP8 packets."""

from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import sys

from balanced_k4_20261115.overlay import eligible
from balanced_k4_packet_20261115.policy import selected_rows
from task4_indexer_cap_worker.extension import IndexerCallCapWorkerExtension


ENV = "TASK4_AGENTX_PACKET_MAC"
ROWS = frozenset((420, 448, 480, 512))
PARENT_CTAS = 376
MARKER = "[task4-agentx-packet-mac] "
PINS = {
    "packet_impl.py": "0e3721cff6ae8ac92614d4c2c9754587642f7cf20de54d1f78ec19587c499693",
    "packet_dynamic.py": "ead9c44dd912330f91e1c085b62befbfd7fa415d5799b1bbe8cea70224a95e07",
}


def with_capture_cap(original, is_capturing, report, cap):
    seen = set()

    @wraps(original)
    def resolve(experts, rows, hidden, intermediate, topk, max_rows, **kwargs):
        compiled, ctas = original(experts, rows, hidden, intermediate, topk, max_rows, **kwargs)
        if (
            (experts, hidden, intermediate, topk) != (64, 4096, 2048, 6)
            or rows not in ROWS
            or kwargs.get("planned_num_tokens") != rows
            or kwargs.get("planned_tile_m") not in (16, 32)
            or kwargs.get("activation") != "silu"
            or kwargs.get("quant_mode") != "w4a8_mx"
            or not kwargs.get("w4a8_repacked")
            or any(kwargs.get(key) for key in (
                "w4a8_n64_repacked", "direct_routing", "deterministic_output",
                "external_route_plan", "trellis_bits",
            ))
            or not is_capturing()
        ):
            return compiled, ctas
        selected = cap if ctas == PARENT_CTAS else ctas
        key = rows, kwargs["planned_tile_m"], ctas, str(kwargs["topk_ids_dtype"])
        if key not in seen:
            seen.add(key)
            report({"event": "capture", "global_rows": rows, "routed_rows": rows * topk,
                    "planned_tile_m": key[1], "ids_dtype": key[3], "parent_ctas": ctas,
                    "selected_ctas": selected, "applied": selected < ctas})
        return compiled, selected

    return resolve


class AgentXPacketMACWorkerExtension(IndexerCallCapWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        import torch
        from packed_fp8_transport_research.fused import packet_impl
        from vllm.config import CUDAGraphMode

        config = self.vllm_config
        if (not eligible(config)
                or config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
                or not ROWS.issubset(selected_rows())):
            raise RuntimeError("Packet CTA experiment requires the Task4 K4 pure-decode packet graphs")
        cap = int(os.environ[ENV])
        if not 188 <= cap < PARENT_CTAS:
            raise ValueError(f"{ENV} must be between 188 and 375 CTAs")
        source_root = Path(__file__).resolve().parent.parent / "packed_fp8_transport_research/fused"
        source = source_root / "packet_impl.py"
        original = packet_impl._get_dynamic_kernel
        if (
            Path(packet_impl.__file__).resolve() != source
            or Path(original.__code__.co_filename).resolve() != source
            or hasattr(original, "__wrapped__")
            or any(hashlib.sha256((source_root / name).read_bytes()).hexdigest() != digest
                   for name, digest in PINS.items())
        ):
            raise RuntimeError("Unexpected packet kernel source or resolver")

        identity = {"pid": os.getpid(), "rank": config.parallel_config.data_parallel_rank,
                    "generation": os.environ["TASK4_LAUNCH_GENERATION"]}

        def report(payload):
            print(MARKER + json.dumps({**identity, **payload}, sort_keys=True), file=sys.stderr, flush=True)

        packet_impl._get_dynamic_kernel = with_capture_cap(
            original, torch.cuda.is_current_stream_capturing, report, cap,
        )
        report({"event": "installed", "global_rows": sorted(ROWS), "cap_ctas": cap, "source_pins": PINS})

