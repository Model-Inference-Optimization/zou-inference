"""Opt-in, source-pinned C4A long-prefill FullTile overlay.
Defaults off. No installed source is changed. Composes the current budget worker.
"""
from __future__ import annotations
import contextvars, functools, hashlib, json, os, sys
from pathlib import Path
from .policy import PrefillContract, fulltile_eligible

MARKER="TASK3_SM120_C4_FULLTILE_V1"
_CONTEXT=contextvars.ContextVar("task3_fulltile_context",default=None)
_STATS={"enabled":False,"fulltile_calls":0,"fallback_calls":0,"padding_safe_maps":0}
_INSTALLED=False

def _cpu_values(t, n):
    if t is None or getattr(getattr(t,"device",None),"type",None)!="cpu":
        return None
    return tuple(int(x) for x in t[:n].tolist())

def _host_contract(layer,q,compressed,swa,metadata):
    n=int(metadata.num_prefills)
    if n<=0 or metadata.prefill_left_visible is not None or metadata.prefill_right_visible is not None:
        return None
    qlens=_cpu_values(metadata.prefill_query_lens_cpu,n)
    seqs=_cpu_values(metadata.prefill_seq_lens_cpu,n)
    if qlens is None or seqs is None:
        return None
    # Exclude tiny spec-as-prefill/draft shapes. Real long-prefill rows are
    # exact host metadata; async decode upper bounds never enter this hook.
    if any(x<=4 for x in qlens):
        return None
    import torch
    packed=(q.dtype==torch.bfloat16 and swa.dtype==torch.uint8 and
        compressed is not None and compressed.dtype==torch.uint8)
    width=getattr(getattr(layer,"topk_indices_buffer",None),"shape",(0,0))[-1]
    return PrefillContract(
        compress_ratio=int(layer.compress_ratio),window_size=int(layer.window_size),
        topk=int(width),query_lens=qlens,seq_lens=seqs,query_rows=int(q.shape[0]),
        causal=True,padded=sum(qlens)!=int(q.shape[0]),
        bounded_replay=bool(getattr(layer.swa_cache_layer,"bounded_replay",False)),
        image_visibility=False,exact_prefill_lengths=True,packed_fp8_dsv4=packed)

def verify_sources():
    import vllm,flashinfer
    roots={"vllm":Path(vllm.__file__).parent,"flashinfer":Path(flashinfer.__file__).parent}
    manifest=json.loads((Path(__file__).parent/"source-manifest.json").read_text())
    for package,entries in manifest["sources"].items():
        for rel,expected in entries.items():
            got=hashlib.sha256((roots[package]/rel).read_bytes()).hexdigest()
            if got!=expected:
                raise RuntimeError(f"{MARKER}: source changed: {package}/{rel}")
    return manifest

def install_worker(worker):
    global _INSTALLED
    if os.environ.get("TASK3_SM120_C4_FULLTILE","0")!="1":
        return {"enabled":False,"marker":MARKER}
    config=getattr(worker,"vllm_config",None)
    parallel=getattr(config,"parallel_config",getattr(worker,"parallel_config",None))
    if bool(getattr(parallel,"enable_dbo",False)):
        raise RuntimeError(f"{MARKER}: DBO combination has not been qualified")
    if _INSTALLED:
        return dict(_STATS,marker=MARKER)
    verify_sources()
    import torch
    from flashinfer.mla import SparseMLASm120Wrapper
    from vllm.models.deepseek_v4.nvidia import flashinfer_sparse as module
    from .mapping import compute_global_topk_indices_and_lens as safe_map
    cls=module.DeepseekV4FlashInferSM120Attention
    native_prefill=cls._forward_prefill
    native_launch=module.flashinfer_trtllm_batch_decode_sparse_mla_dsv4
    native_map=module.compute_global_topk_indices_and_lens

    @functools.wraps(native_prefill)
    def prefill(layer,q,compressed_k_cache,swa_k_cache,output,attn_metadata,swa_metadata):
        contract=_host_contract(layer,q,compressed_k_cache,swa_k_cache,swa_metadata)
        eligible=contract is not None and fulltile_eligible(contract)
        token=_CONTEXT.set((layer,contract) if eligible else None)
        try:
            return native_prefill(layer,q,compressed_k_cache,swa_k_cache,
                output,attn_metadata,swa_metadata)
        finally:
            _CONTEXT.reset(token)

    @functools.wraps(native_map)
    def mapping(*args,**kwargs):
        if _CONTEXT.get() is not None:
            _STATS["padding_safe_maps"]+=1
            return safe_map(*args,**kwargs)
        return native_map(*args,**kwargs)

    @functools.wraps(native_launch)
    def launch(*args,**kwargs):
        ctx=_CONTEXT.get()
        if ctx is not None and not args:
            layer,contract=ctx
            q=kwargs["query"]
            si=kwargs["sparse_indices"]
            ei=kwargs.get("extra_sparse_indices")
            if (q.shape[0]>64 and ei is not None and
                si.shape[-1]==contract.window_size and ei.shape[-1]==contract.topk and
                q.dtype==torch.bfloat16 and kwargs.get("kv_layout")=="NHD" and
                float(kwargs.get("bmm2_scale",1.))==1.):
                # Native mapping leaves positive indices on padding rows and
                # communicates invalidity only with lens=0. safe_map above
                # fused that validity into -1 indices, preserving zero outputs
                # even though this FullTile launch intentionally omits lens.
                runner=getattr(layer,"_task3_fulltile_runner",None)
                if runner is None:
                    runner=SparseMLASm120Wrapper(device=q.device)
                    layer._task3_fulltile_runner=runner
                runner.run(q,kwargs["swa_kv_cache"],si,kwargs["out"],
                    kwargs["bmm1_scale"],attn_sink=kwargs.get("sinks"),
                    extra_kv_cache=kwargs["compressed_kv_cache"],extra_indices=ei)
                _STATS["fulltile_calls"]+=1
                return kwargs["out"]
        _STATS["fallback_calls"]+=1
        return native_launch(*args,**kwargs)

    cls._forward_prefill=prefill
    module.compute_global_topk_indices_and_lens=mapping
    module.flashinfer_trtllm_batch_decode_sparse_mla_dsv4=launch
    _INSTALLED=True
    _STATS["enabled"]=True
    return dict(_STATS,marker=MARKER)

def status():
    return dict(_STATS,marker=MARKER)

class Task3FullTileWorkerExtension:
    def init_worker_extension(self):
        from vllm.logger import init_logger
        result=install_worker(self)
        init_logger("vllm.task3.c4_fulltile").info("%s installed %s",MARKER,result)
    def task3_fulltile_status(self):
        return status()

# The baseline extension module uses absolute sibling imports. Add its own
# task3 directory only inside this worker process; no shared dependency changes.
_budget_dir=Path(__file__).resolve().parent.parent/"spec_budget_research"
if str(_budget_dir) not in sys.path:
    sys.path.insert(0,str(_budget_dir))
from continuous_budget_nightly import Task3ContinuousBudgetWorkerExtension

class Task3FullTileBudgetWorkerExtension(Task3ContinuousBudgetWorkerExtension):
    def init_worker_extension(self):
        super().init_worker_extension()
        from vllm.logger import init_logger
        result=install_worker(self)
        init_logger("vllm.task3.c4_fulltile").info("%s installed %s",MARKER,result)
    def task3_fulltile_status(self):
        return status()
