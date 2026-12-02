"""Restore known 320K-profile native attention workspace capacity, no math change."""
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path

NATIVE_SHA='6db441e2e26f5ee03d07c596c2770df5106bd48de12b691a98bde5be9081c8a3'
OLD=128*1024*1024;CAPACITY=512*1024*1024
_STATE=None


def apply(module,config):
    if config.model_config.max_model_len!=327680 or config.scheduler_config.max_num_seqs!=32 or config.scheduler_config.max_num_batched_tokens!=8576:raise RuntimeError('ExactEPdiag320K/32/8576 only')
    if module._flashinfer_dsv4_workspace_by_device:raise RuntimeError('Setworkspace capacity before ANYallocation/profile/graph')
    if module._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE!=OLD:raise RuntimeError('Native128MiB source constant required')
    before=module.get_flashinfer_dsv4_workspace
    module._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE=CAPACITY
    if module.get_flashinfer_dsv4_workspace is not before:raise RuntimeError('Attention allocator function changed')
    return dict(active=True,old_bytes=OLD,new_bytes=CAPACITY,extra_reservation_bytes=CAPACITY-OLD,
                max_model_len=327680,max_num_seqs=32,max_num_batched_tokens=8576,
                max_target_decode_tokens=192,attention_math_changed=False,original_allocator_retained=True,
                allocation='original native getter lazily allocates512MiB during profiling beforecapture; nohotgrow/no fallback',
                source_sha256=NATIVE_SHA)


def install(worker):
    global _STATE
    if _STATE is not None:raise RuntimeError('Freshworkspace capacity install only')
    runner=worker.model_runner
    if getattr(runner,'model',None)is not None or getattr(runner,'cudagraph_manager',None)is not None:raise RuntimeError('Beforemodel/graph only')
    from vllm.models.deepseek_v4.nvidia import flashinfer_sparse as native
    if sha256(Path(native.__file__).read_bytes()).hexdigest()!=NATIVE_SHA:raise RuntimeError('PinnednativeDSV4 sparse workspace source required')
    if Path(inspect.getsourcefile(native.get_flashinfer_dsv4_workspace)).resolve()!=Path(native.__file__).resolve():raise RuntimeError('Originalnativeworkspace allocator required')
    _STATE=apply(native,worker.vllm_config)
    print('[epdiag-attention-workspace] '+json.dumps(dict(_STATE,generation=os.environ['TASK4_LAUNCH_GENERATION'],rank=worker.vllm_config.parallel_config.data_parallel_rank)),flush=True)
    return _STATE
