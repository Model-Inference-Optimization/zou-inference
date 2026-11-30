"""Task3 composition: native K3, varlen target graphs, mixed consensus, optional C128."""
import json
import os
import sys
from pathlib import Path
from fulltile_streams_research.extension import Task3PacketFullTileStreamsWorkerExtension
from nonadaptive_varlen_20261114 import overlay as varlen
from mixed_consensus_20261114.overlay import install_worker as install_mixed

class Task3StructuralComboWorkerExtension(Task3PacketFullTileStreamsWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        state = {"varlen": varlen.install(self), "mixed": install_mixed(self)}
        if os.environ.get("TASK3_C128_QUERYGROUP") == "1":
            gate = Path(os.environ["TASK3_C128_QUERYGROUP_GATE"]).resolve(strict=True)
            gate.relative_to(Path("/home/zoujiarui/aiinfra/task4/results"))
            evidence = json.loads(gate.read_text())
            if not evidence.get("passed") or len(evidence.get("cases", [])) != 5:
                raise RuntimeError("A complete C128 GPU numerical gate is required")
            from c128_querygroup_20261114.integration import install
            state["c128"] = {**install(), "gate": str(gate)}
        print("[task3-structural-combo] " + json.dumps(state), file=sys.stderr, flush=True)
    def task3_nonadaptive_varlen_status(self):
        return varlen.status()
