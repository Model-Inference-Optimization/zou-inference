"""Eager-only in-place Q normalization; native KV encoding remains unchanged.
The projected Q has exactly one consumer and can be overwritten after its GEMM.
Graphs, compilation, padding and other cache formats retain the allocating op.
"""
import functools, hashlib, os
from pathlib import Path
import torch
from workspace_reuse_20261114.qnorm_candidate import _qnorm_rope_out_kernel

_STATE = {"active": False, "calls": 0, "fallbacks": 0, "eliminated_output_bytes": 0}

def apply(q, kv, cache, slots, positions, phase, eps, block_size):
    if q.dtype != torch.bfloat16 or q.ndim != 3 or tuple(q.shape[1:]) != (64,512) or not q.is_contiguous():
        raise ValueError("Expected contiguous BF16 Q[N,64,512]")
    if kv.dtype != q.dtype or kv.shape != (q.shape[0],512) or not kv.is_contiguous():
        raise ValueError("Expected contiguous BF16 KV[N,512]")
    if positions.dtype != torch.int64 or positions.shape != (q.shape[0],) or phase.dtype != torch.float32 or phase.ndim != 2 or phase.shape[1] != 64:
        raise ValueError("Unexpected rotary input ABI")
    if len({q.device,kv.device,cache.device,slots.device,positions.device,phase.device}) != 1 or q.device.type != "cuda":
        raise ValueError("Expected one CUDA device")
    if cache.dtype != torch.uint8 or cache.ndim != 2 or slots.dtype != torch.int64 or slots.ndim != 1 or slots.numel() > q.shape[0]:
        raise ValueError("Unexpected paged cache ABI")
    # This native launch has no Q read/write and allocates a zero-element output.
    torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(q,kv,cache,slots,positions,phase,0,float(eps),int(block_size),False,False,True,False)
    if q.shape[0]:
        _qnorm_rope_out_kernel[(q.shape[0],64)](q,positions,phase,q,q.shape[0],64,64,float(eps),num_warps=4)
    return q

def install():
    from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import DeepseekV4FlashInferSM120Attention
    cls=DeepseekV4FlashInferSM120Attention
    if _STATE["active"] or hasattr(cls,"_task4_qnorm_inplace"):
        raise RuntimeError("Already installed")
    original=cls._fused_qnorm_rope_kv_insert
    @functools.wraps(original)
    def wrapped(module,q,kv,positions,metadata):
        if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            return original(module,q,kv,positions,metadata)
        cache=module.swa_cache_layer.kv_cache
        item=metadata.get(module.swa_cache_layer.prefix) if isinstance(metadata,dict) else None
        if (item is None or cache.dtype!=torch.uint8 or q.dtype!=torch.bfloat16 or q.device.type!="cuda" or q.ndim!=3
            or tuple(q.shape[1:])!=(64,512) or module.padded_heads!=64 or not q.is_contiguous() or not kv.is_contiguous()):
            _STATE["fallbacks"]+=1
            return original(module,q,kv,positions,metadata)
        result=apply(q,kv,cache.view(cache.shape[0],-1),item.slot_mapping,positions,module.rotary_emb.cos_sin_cache,module.eps,item.block_size)
        _STATE["calls"]+=1;_STATE["eliminated_output_bytes"]+=q.numel()*q.element_size()
        return result
    cls._fused_qnorm_rope_kv_insert=wrapped
    cls._task4_qnorm_inplace=True
    _STATE.update(active=True,generation=os.environ.get("TASK4_LAUNCH_GENERATION"),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return status()

def status():return dict(_STATE)
