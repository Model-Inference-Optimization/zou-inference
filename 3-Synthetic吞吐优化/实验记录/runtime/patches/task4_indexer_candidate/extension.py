"""Candidate011: cap256/K4 worker with process-local dense-indexer kernel."""
import json,os,sys
from task4_indexer_cap_worker.extension import IndexerCallCapWorkerExtension
class IndexerFragpairWorkerExtension(IndexerCallCapWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        from task4_indexer_candidate.integration import install
        state=install()
        if not state.get('active'):raise RuntimeError('Indexer fragpair did not install')
        self._task4_indexer_fragpair_activation={**state,'pid':os.getpid(),'rank':getattr(self,'rank',None),'data_parallel_rank':getattr(self.vllm_config.parallel_config,'data_parallel_rank',None)}
        print('[task4-indexer-fragpair] '+json.dumps(self._task4_indexer_fragpair_activation,sort_keys=True),file=sys.stderr,flush=True)
    def task4_indexer_fragpair_status(self):
        from task4_indexer_candidate.integration import get_stats
        return {**self._task4_indexer_fragpair_activation,'stats':get_stats()}
