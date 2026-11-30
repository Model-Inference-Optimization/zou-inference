from ragged_pipeline_20261114.extension import Task3RaggedPipelineWorkerExtension
import json,sys
class Task3ExecutionPipelineWorkerExtension(Task3RaggedPipelineWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        from workspace_reuse_20261114.moe_gather import install
        state=install(max_rows=32768,max_cached_bytes=1024**3)
        from workspace_reuse_20261114.qnorm_candidate import install_draft_context_kv_only
        kv_state=install_draft_context_kv_only()
        print('[task3-execution-pipeline] '+json.dumps({'gather':state,'draft_kv':kv_state}),file=sys.stderr,flush=True)
    def task3_execution_pipeline_status(self):
        import torch
        from ragged_pipeline_20261114.overlay import status
        from workspace_reuse_20261114 import moe_gather
        stats=torch.cuda.memory_stats()
        keys=['num_alloc_retries','num_ooms','num_sync_all_streams','num_device_alloc','num_device_free',
              'allocated_bytes.all.current','reserved_bytes.all.current','inactive_split_bytes.all.current']
        return {'ragged':status(),'allocator_backend':torch.cuda.memory.get_allocator_backend(),
                'allocator':{k:stats.get(k) for k in keys}}
