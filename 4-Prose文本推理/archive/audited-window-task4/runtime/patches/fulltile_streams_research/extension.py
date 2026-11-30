"""Compose stream-isolated long-prefill attention with packet/graph overlap."""
import json,sys
from packet_graph_overlap_research.integration import Task3PacketGraphWorkerExtension
from . import worker
class Task3PacketFullTileStreamsWorkerExtension(Task3PacketGraphWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        state=worker.install_worker(self)
        print("[task3-fulltile-streams] "+json.dumps(state),file=sys.stderr,flush=True)
    def task3_fulltile_streams_status(self):
        return worker.status()
