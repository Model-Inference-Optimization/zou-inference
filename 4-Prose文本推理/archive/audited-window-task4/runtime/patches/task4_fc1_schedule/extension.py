"""Fresh-worker FC1 tile variant composition with optional retained indexer."""
import json,os,sys
from task4_indexer_cap_worker.extension import IndexerCallCapWorkerExtension

class FC1ScheduleWorkerExtension(IndexerCallCapWorkerExtension):
    def init_worker_extension(self):
        if os.environ.get('TASK4_ATTENTION_NATIVE_LOAD')=='1':
            from task4_attention_second.serving import install as install_attention
            self._task4_attention_native=install_attention()
            print('[task4-attention-native] '+json.dumps({'pid':os.getpid(),'rank':getattr(self.vllm_config.parallel_config,'data_parallel_rank',None),'module_name':self._task4_attention_native['module_name']},sort_keys=True),file=sys.stderr,flush=True)
        super().init_worker_extension()
        if os.environ.get('TASK4_INDEXER_FRAGPAIR')=='1':
            from task4_indexer_candidate.integration import install as install_indexer
            self._task4_retained_indexer=install_indexer()
        if os.environ.get('TASK4_INDEXER_RAGGED')=='1':
            from task4_indexer_ragged.integration import install as install_indexer_ragged
            self._task4_retained_ragged=install_indexer_ragged()
        from task4_fc1_schedule.integration import install
        self._task4_fc1_schedule=install(self)
        record={**self._task4_fc1_schedule,'pid':os.getpid(),'rank':getattr(self,'rank',None),'data_parallel_rank':getattr(self.vllm_config.parallel_config,'data_parallel_rank',None)}
        print('[task4-fc1-schedule] '+json.dumps(record,sort_keys=True),file=sys.stderr,flush=True)

    def task4_fc1_schedule_status(self):
        from task4_fc1_schedule.integration import status
        return {**status(),'pid':os.getpid(),'data_parallel_rank':getattr(self.vllm_config.parallel_config,'data_parallel_rank',None)}

    def task3_execution_pipeline_status(self):
        result=super().task3_execution_pipeline_status()
        result['fc1_schedule_overlay']=self.task4_fc1_schedule_status()
        result['fc1_parent_factory_replaced']=True
        return result

    def task4_indexer_ragged_status(self):
        from task4_indexer_ragged.integration import get_stats
        return {'active':bool(getattr(self,'_task4_retained_ragged',{}).get('active')),'stats':get_stats(),'pid':os.getpid(),'data_parallel_rank':getattr(self.vllm_config.parallel_config,'data_parallel_rank',None)}

    def task4_attention_native_status(self):
        from task4_attention_second.serving import status
        return {**status(),'pid':os.getpid(),'data_parallel_rank':getattr(self.vllm_config.parallel_config,'data_parallel_rank',None)}
