"""Compose nonadaptive varlen target graphs with the current qualified combo."""
import json,sys
from moe_fp8_packet_regquant_20261114.integration import Task3PacketFullTileRegquantWorkerExtension
from . import overlay
class Task3NonadaptiveVarlenWorkerExtension(Task3PacketFullTileRegquantWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        state=overlay.install(self)
        print("[task3-nonadaptive-varlen] "+json.dumps(state),file=sys.stderr,flush=True)
    def task3_nonadaptive_varlen_status(self):
        return overlay.status()
