"""Scoped K5 worker composition; native profile and parent guards retained."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import task4_agentx_k5 as native
from task4_agentx_transient_reserve import AgentXTransientReserveWorkerExtension

ORIGINAL_K5_SHA='551fd61009192856103d236d8fc6e9de76ef75145aeb0bbe08be058f52c82ffc'
EXTENSION='task4_agentx_combo_k5.AgentXComboK5WorkerExtension'
SCHEDULERS=frozenset({'task4_agentx_remaining_prefill.RemainingPrefillScheduler',
 'task4_agentx_remaining_prefill.RemainingReadyKVPrefillScheduler'})


def verify_local_sources():
    pins=json.loads((Path(__file__).resolve().parent/'bootstrap-source-pins.json').read_text())
    for item in pins['files']:
        path=Path(item['path']) if item['scope']=='original' else Path(__file__).resolve().parent/item['path']
        if sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise RuntimeError('Combo source drift '+str(path))
    # Native K5 owns all its profile/manifest/native binding checks.
    if sha256(Path(native.__file__).read_bytes()).hexdigest()!=ORIGINAL_K5_SHA:
        raise RuntimeError('Original AgentX K5 source changed')


class AgentXComboK5WorkerExtension(AgentXTransientReserveWorkerExtension):
    def init_worker_extension(self):
        verify_local_sources()
        config=self.vllm_config;parallel=config.parallel_config
        compilation=config.compilation_config;speculation=config.speculative_config
        if (os.environ.get('TASK4_RUNTIME')!='1'
            or os.environ.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3'
            or os.environ.get('TASK4_AGENTX_RECOMPUTE_COST')!='1'
            or os.environ.get('TASK4_AGENTX_NEW_WORK_WEIGHT')!='4'
            or os.environ.get('TASK3_SPEC_TOKENS')!='5'
            or os.environ.get('TASK4_TRANSIENT_RESERVE_GIB')!='2'
            or parallel.worker_extension_cls!=EXTENSION
            or config.scheduler_config.scheduler_cls not in SCHEDULERS
            or config.model_config.max_model_len!=327680
            or (speculation.method,speculation.num_speculative_tokens)!=('dspark',5)
            or compilation.cudagraph_mode.name!='FULL_DECODE_ONLY'
            or compilation.max_decode_cudagraph_capture_tokens!=192):
            raise RuntimeError('Unexpected qualified-shape AgentX combo K5 configuration')
        self._task4_agentx_k5=native.install_profile_bindings()
        super().init_worker_extension()
        identity=self._task4_indexer_call_cap_activation
        print('[task4-agentx-k5] '+json.dumps({**self._task4_agentx_k5,
            'pid':os.getpid(),'rank':identity['data_parallel_rank'],
            'generation':os.environ['TASK4_LAUNCH_GENERATION'],
            'retains_indexer_call_cap':identity['active'],
            'combo_worker':EXTENSION,'combo_scheduler':config.scheduler_config.scheduler_cls,
            'original_k5_source_sha256':ORIGINAL_K5_SHA,
            'combo_gpu_qualified':False},sort_keys=True),file=sys.stderr,flush=True)
