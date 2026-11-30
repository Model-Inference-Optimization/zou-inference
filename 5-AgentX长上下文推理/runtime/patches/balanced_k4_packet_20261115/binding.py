"""Fresh-process integration; no package or baseline source writes."""
from pathlib import Path
import json
from .policy import selected_rows
from . import mixed_overlay
def install():
    from packed_fp8_transport_research.fused import worker_bootstrap as packet
    from mixed_packet_20261114 import overlay as mixed
    if packet._STATE is not None or mixed._STATE is not None:
        raise RuntimeError("K4 packet extension must precede model and transport installation")
    packet.selected_rows=selected_rows
    mixed.install=mixed_overlay.install
    mixed.status=mixed_overlay.status
    return {"selected_global_rows":sorted(selected_rows()),"max_decode_rows":640,
            "mixed_capture":"unknown large mixed shapes remain eager only",
            "math":"original FP8 packet, FC1 register epilogue and BF16 finalize"}
