"""Balanced SOTA + K4 + complete K4 packet graph coverage."""
import json,sys
from pathlib import Path
from balanced_k4_20261115.extension import BalancedK4WorkerExtension
class BalancedK4PacketWorkerExtension(BalancedK4WorkerExtension):
    def init_worker_extension(self):
        gate_path=Path(__file__).with_name("gate-evidence.json")
        gate=json.loads(gate_path.read_text())
        if not gate.get("passed") or gate.get("full_model_quality_established") is not False:
            raise RuntimeError("Four-rank K4 packet numerical evidence required")
        from .binding import install
        self._task3_k4_packet=install()
        super().init_worker_extension()
        from packed_fp8_transport_research.fused.worker_bootstrap import snapshot
        state=snapshot()
        if not state["installed"] or 640 not in state["configuration"]["global_rows"]:
            raise RuntimeError("K4 packet installation missing")
        self._task3_k4_packet["gate"]=str(gate_path)
        self._task3_k4_packet["transport"]=state
        print("[task3-k4-packet] "+json.dumps(self._task3_k4_packet),file=sys.stderr,flush=True)
    def task3_execution_pipeline_status(self):
        result=super().task3_execution_pipeline_status()
        from .mixed_overlay import status
        result["mixed_packet"]=status()
        result["balanced_k4_packet"]=self._task3_k4_packet
        result["balanced_k4"]=dict(result["balanced_k4"],packet_capture_above512="selected K4 packet rows through640; unknown mixed shapes remain eager-only")
        return result
