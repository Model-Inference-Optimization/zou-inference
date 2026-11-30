"""Compose nonadaptive varlen target graphs with the current qualified combo."""
import json,sys
from pathlib import Path
from reuse_fusion_20261114.extension import Task3ReuseFusionWorkerExtension
from structural_combo_20261114 import extension as structural_combo
from . import mixed_overlay, overlay

_K3_OVERLAY = Path("/home/zoujiarui/aiinfra/task3/runtime/patches/nonadaptive_varlen_20261114/overlay.py")
_K3_MIXED_OVERLAY = Path("/home/zoujiarui/aiinfra/task3/runtime/patches/mixed_consensus_20261114/overlay.py")

def bind_k4_overlay():
    current = Path(structural_combo.varlen.__file__).resolve()
    if current != _K3_OVERLAY.resolve():
        raise RuntimeError("Unexpected structural-combo varlen module: " + str(current))
    structural_combo.varlen = overlay
    current_mixed = Path(structural_combo.install_mixed.__code__.co_filename).resolve()
    if current_mixed != _K3_MIXED_OVERLAY.resolve():
        raise RuntimeError("Unexpected structural-combo mixed module: " + str(current_mixed))
    structural_combo.install_mixed = mixed_overlay.install_worker
    return {"replaced_varlen": str(current),
            "selected_varlen": str(Path(overlay.__file__).resolve()),
            "replaced_mixed": str(current_mixed),
            "selected_mixed": str(Path(mixed_overlay.__file__).resolve())}

class Task3K4WorkerExtension(Task3ReuseFusionWorkerExtension):
    def init_worker_extension(self):
        binding = bind_k4_overlay()
        print("[task3-nonadaptive-varlen-k4-binding] " + json.dumps(binding),
              file=sys.stderr, flush=True)
        super().init_worker_extension()
    def task3_nonadaptive_varlen_status(self):
        return overlay.status()
