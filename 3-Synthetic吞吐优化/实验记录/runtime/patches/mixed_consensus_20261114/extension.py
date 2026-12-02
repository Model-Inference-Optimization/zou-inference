"""Compose the candidate with the existing packet/FullTile worker startup."""
import json
import sys
from fulltile_streams_research.extension import Task3PacketFullTileStreamsWorkerExtension
from .overlay import install_worker

class Task3MixedConsensusWorkerExtension(Task3PacketFullTileStreamsWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        state = install_worker(self)
        print("[task3-mixed-consensus] "+json.dumps(state), file=sys.stderr, flush=True)
