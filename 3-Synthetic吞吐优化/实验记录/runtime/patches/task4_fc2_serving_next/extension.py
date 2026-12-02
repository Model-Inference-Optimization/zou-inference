"""Fresh-worker FC2 coverage composition. Frozen operator chain is untouched."""
import json,os,sys
from task4_indexer_cap_worker.extension import IndexerCallCapWorkerExtension
class FC2CoverageWorkerExtension(IndexerCallCapWorkerExtension):
    def init_worker_extension(self):
        if os.environ.get("TASK4_FC2_SERVING_NEXT")!="1" or os.environ.get("TASK4_FC2_METADATA")!="1":
            raise RuntimeError("Explicit next FC2 coverage flags required")
        footer=os.environ.get("TASK4_ATTENTION_PARALLEL_FOOTER")=="1"
        native=os.environ.get("TASK4_ATTENTION_NATIVE_LOAD")=="1"
        if footer and native:raise RuntimeError("Select one attention implementation")
        if footer:
            from task4_operator_next.attention_serving import install
            self._task4_attention_next=install()
        elif native:
            from task4_attention_second.serving import install
            self._task4_attention_next=install()
        else:raise RuntimeError("An explicitly gated attention implementation is required")
        super().init_worker_extension()
        from task4_indexer_ragged.integration import install as install_indexer
        from task4_fc1_schedule.integration import install as install_fc1
        if os.environ.get("TASK4_INDEXER_RAGGED")!="1":
            raise RuntimeError("Next operator chain retains ragged indexer")
        self._task4_retained_ragged=install_indexer()
        self._task4_fc1_schedule=install_fc1(self)
        if os.environ.get("TASK4_FC2_METADATA")=="1":
            from task4_fc2_serving_next.integration import install as install_fc2
            self._task4_fc2_metadata=install_fc2(self)
        if os.environ.get("TASK4_PACKET_VECTOR")=="1":
            from task4_packet_vector.integration import install as install_packet
            self._task4_packet_vector=install_packet(self)
        print("[task4-fc2-coverage] "+json.dumps({
            "pid":os.getpid(),"data_parallel_rank":getattr(self.vllm_config.parallel_config,"data_parallel_rank",None),
            "attention":self._task4_attention_next,"fc1":self._task4_fc1_schedule,
            "indexer":self._task4_retained_ragged,
            "fc2":getattr(self,"_task4_fc2_metadata",{"active":False}),
            "packet":getattr(self,"_task4_packet_vector",{"active":False}),
            "generation":os.environ.get("TASK4_LAUNCH_GENERATION")
        },sort_keys=True),file=sys.stderr,flush=True)
    def task4_attention_native_status(self):
        if os.environ.get("TASK4_ATTENTION_PARALLEL_FOOTER")=="1":
            from task4_operator_next.attention_serving import status
        else:
            from task4_attention_second.serving import status
        return {**status(),"pid":os.getpid(),"data_parallel_rank":getattr(self.vllm_config.parallel_config,"data_parallel_rank",None)}
    def task4_fc1_schedule_status(self):
        from task4_fc1_schedule.integration import status
        return {**status(),"pid":os.getpid(),"data_parallel_rank":getattr(self.vllm_config.parallel_config,"data_parallel_rank",None)}
    def task4_fc2_metadata_status(self):
        if not getattr(self,"_task4_fc2_metadata",{}).get("active"):
            return {"active":False,"pid":os.getpid(),"data_parallel_rank":getattr(self.vllm_config.parallel_config,"data_parallel_rank",None)}
        from task4_fc2_serving_next.integration import status
        return {**status(),"pid":os.getpid(),"data_parallel_rank":getattr(self.vllm_config.parallel_config,"data_parallel_rank",None)}
    def task4_indexer_ragged_status(self):
        from task4_indexer_ragged.integration import get_stats
        return {"active":bool(self._task4_retained_ragged.get("active")),"stats":get_stats(),"pid":os.getpid()}
    def task4_packet_vector_status(self):
        from task4_packet_vector.integration import status
        return {**status(),"pid":os.getpid()}
    def task3_execution_pipeline_status(self):
        result=super().task3_execution_pipeline_status()
        result["fc1_schedule_overlay"]=self.task4_fc1_schedule_status()
        result["attention_overlay"]=self.task4_attention_native_status()
        result["fc2_metadata_overlay"]=self.task4_fc2_metadata_status()
        result["packet_vector_overlay"]=self.task4_packet_vector_status()
        return result
