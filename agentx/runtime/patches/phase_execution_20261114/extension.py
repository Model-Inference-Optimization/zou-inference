"""Actual-length execution, mixed packet transport and phase scheduling."""
import json,sys
from execution_pipeline_20261114.extension import Task3ExecutionPipelineWorkerExtension

class Task3PhaseExecutionWorkerExtension(Task3ExecutionPipelineWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        from mixed_packet_20261114.overlay import install
        print('[task3-mixed-packet] '+json.dumps(install(self.vllm_config)),file=sys.stderr,flush=True)
        from dspark_context_reuse_20261114.overlay import install as install_aux
        print('[task3-dspark-aux-reuse] '+json.dumps(install_aux(min_rows=256,max_cached_bytes=512*1024**2)),file=sys.stderr,flush=True)

    def task3_execution_pipeline_status(self):
        status = super().task3_execution_pipeline_status()
        from workspace_reuse_20261114.moe_gather import status as gather_status
        from workspace_reuse_20261114.qnorm_candidate import draft_context_status
        from mixed_packet_20261114.overlay import status as mixed_status
        status['gather'] = gather_status()
        status['draft_kv'] = draft_context_status()
        status['mixed_packet'] = mixed_status()
        from dspark_context_reuse_20261114.overlay import status as aux_status
        status['aux_reuse'] = aux_status()
        return status
