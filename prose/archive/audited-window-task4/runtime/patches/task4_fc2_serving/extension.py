"""Optional stand-alone extension; composite loaders may call install after FC1."""
import json,os,sys
from task4_fc1_schedule.extension import FC1ScheduleWorkerExtension
class FC2MetadataWorkerExtension(FC1ScheduleWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        from .integration import install
        self._task4_fc2_metadata=install(self)
        print('[task4-fc2-metadata] '+json.dumps(self.task4_fc2_metadata_status(),sort_keys=True),file=sys.stderr,flush=True)
    def task4_fc2_metadata_status(self):
        from .integration import status
        return {**status(),'pid':os.getpid(),'data_parallel_rank':getattr(self.vllm_config.parallel_config,'data_parallel_rank',None)}
    def task3_execution_pipeline_status(self):
        result=super().task3_execution_pipeline_status()
        result['fc2_metadata_overlay']=self.task4_fc2_metadata_status()
        return result
