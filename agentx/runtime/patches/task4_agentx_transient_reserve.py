"""Add transient memory headroom to the Peak006 AgentX worker."""

import json
import os
import sys

from task4_indexer_cap_worker.extension import IndexerCallCapWorkerExtension
from task4_transient_reserve_next import reserve


class AgentXTransientReserveWorkerExtension(IndexerCallCapWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        state = reserve.install()
        identity = self._task4_indexer_call_cap_activation
        print(
            "[task4-transient-reserve] " + json.dumps({
                **state, "pid": os.getpid(),
                "data_parallel_rank": identity["data_parallel_rank"],
            }, sort_keys=True),
            file=sys.stderr, flush=True,
        )
