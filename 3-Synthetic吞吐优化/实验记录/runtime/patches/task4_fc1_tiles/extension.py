"""Fresh-worker FC1 tile variant composition with optional retained indexer."""
import json,os,sys
from task4_indexer_cap_worker.extension import IndexerCallCapWorkerExtension

class FC1TileWorkerExtension(IndexerCallCapWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        if os.environ.get('TASK4_INDEXER_FRAGPAIR')=='1':
            from task4_indexer_candidate.integration import install as install_indexer
            self._task4_retained_indexer=install_indexer()
        from task4_fc1_tiles.integration import install
        self._task4_fc1_tiles=install(self)
        record={**self._task4_fc1_tiles,'pid':os.getpid(),'rank':getattr(self,'rank',None),'data_parallel_rank':getattr(self.vllm_config.parallel_config,'data_parallel_rank',None)}
        print('[task4-fc1-tiles] '+json.dumps(record,sort_keys=True),file=sys.stderr,flush=True)

    def task4_fc1_tile_status(self):
        from task4_fc1_tiles.integration import status
        return {**status(),'pid':os.getpid(),'data_parallel_rank':getattr(self.vllm_config.parallel_config,'data_parallel_rank',None)}

    def task3_execution_pipeline_status(self):
        result=super().task3_execution_pipeline_status()
        result['fc1_tile_overlay']=self.task4_fc1_tile_status()
        result['fc1_parent_factory_replaced']=True
        return result
