"""Explicit process-local FP8/async bridge candidate; no automatic installation.

Install only in a NEW worker after nightly async overlay AND FP8 entry.install.
No global receipt or quant buffer: each callback closure retains its own source
payload/scales, and existing async WorkspaceManager lane isolation is retained.
No GPU qualification is claimed by this file or its CPU contract.
"""
from __future__ import annotations
import hashlib, os, sys
from pathlib import Path

_INSTALLED=False

def make_prepare_async(overlay,sync_fp8_prepare,quantize,dispatch_gate,get_forward_context):
    original_async=overlay._prepare_async
    def prepare_async(self,a1,topk_weights,topk_ids,num_experts,expert_map,
                      apply_router_weight_on_input,quant_config,defer_input_quant=False):
        if not defer_input_quant:
            return original_async(self,a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant)
        if apply_router_weight_on_input or self._lora_context is not None:
            raise ValueError("FP8 async bridge excludes input router weighting and LoRA")
        if expert_map is None or num_experts!=256 or expert_map.numel()!=256:
            raise ValueError("FP8 async bridge requires official global E256")
        metadata=get_forward_context().dp_metadata
        sizes=None if metadata is None else metadata.get_chunk_sizes_across_dp_rank()
        global_rows=None if sizes is None else sum(int(n) for n in sizes)
        if global_rows is None or not dispatch_gate(expert_map,global_rows):
            # The native asynchronous BF16 path runs before any source quant.
            return original_async(self,a1,topk_weights,topk_ids,num_experts,expert_map,False,quant_config,defer_input_quant)
        group=overlay._ensure_agrs(self)
        if overlay._B.torch.cuda.is_current_stream_capturing():
            # External eager receipt events must never leak into capture.
            # Unlike the old async overlay, use the installed FP8 sync hook,
            # not the native prepare saved before entry.install().
            result=sync_fp8_prepare(self,a1,topk_weights,topk_ids,num_experts,expert_map,False,quant_config,defer_input_quant)
            return None,lambda:result
        # Called by ModularKernel on this lane/ubatch compute stream. Existing
        # _enqueue records the producer event, switches only the collective,
        # records tensors on the comm stream, and enforces DBO compute entry.
        payload,scale=quantize(a1)
        receipt=overlay._enqueue(
            lambda:group.dispatch(payload,topk_weights,topk_ids,
                is_sequence_parallel=self.is_sequence_parallel,extra_tensors=[scale]),
            (a1,payload,scale,topk_weights,topk_ids),a1.device)
        def receive():
            gathered,weights,ids,extras=receipt.receive()
            if len(extras)!=1:raise ValueError("Expected one FP8 UE8M0 scale extra")
            return gathered,extras[0],None,ids,weights
        return overlay._callbacks(receipt,receive)
    prepare_async._task3_fp8_async_bridge=True
    return prepare_async

def install(overlay=None):
    global _INSTALLED
    if os.environ.get("TASK3_AGRS_FP8_ASYNC_BRIDGE")!="1":
        raise RuntimeError("Explicit TASK3_AGRS_FP8_ASYNC_BRIDGE=1 required")
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as naive
    from vllm.forward_context import get_forward_context
    import source_quant
    cls=naive.MoEPrepareAndFinalizeNaiveDPEPModular
    entry=sys.modules.get(cls.prepare.__module__)
    if entry is None or not hasattr(entry,"dispatch_uses_fp8"):
        raise RuntimeError("The installed synchronous prepare must be the FP8 entry hook")
    if _INSTALLED:
        if not getattr(cls.prepare_async,"_task3_fp8_async_bridge",False):raise RuntimeError("Live async bridge was replaced")
        return metadata(overlay)
    if not entry._INSTALLED:raise RuntimeError("Install FP8 entry before the async bridge")
    if overlay is None:
        overlay=sys.modules.get(cls.prepare_async.__module__)
        if overlay is None or getattr(overlay,"_B",None) is None:
            raise RuntimeError("Pass the exact installed nightly async overlay module")
    if not overlay._INSTALLED or cls.prepare_async is not overlay._prepare_async:
        raise RuntimeError("Bridge requires unwrapped installed nightly prepare_async")
    if cls.finalize_async is not overlay._finalize_async:
        raise RuntimeError("Bridge retains the qualified nightly BF16 finalize_async")
    if not getattr(entry._EXPERTS,"_task3_agrs_fp8",False):raise RuntimeError("Actual PrequantExperts must be registered")
    finalize=cls.finalize_async;allocate=cls._allocate_combine_input
    cls.prepare_async=make_prepare_async(overlay,cls.prepare,source_quant.quantize,entry.dispatch_uses_fp8,get_forward_context)
    assert cls.finalize_async is finalize and cls._allocate_combine_input is allocate
    _INSTALLED=True
    return metadata(overlay)

def metadata(overlay):
    path=Path(__file__).resolve()
    overlay_path=getattr(overlay,"__file__",None)
    overlay_hash=hashlib.sha256(Path(overlay_path).read_bytes()).hexdigest() if overlay_path else None
    return {"candidate":"source FP8 quant -> nightly async byte AG -> PrequantExperts -> existing BF16 async RS","file":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"async_overlay_file":overlay_path,"async_overlay_sha256":overlay_hash,"prepare_async_replaced_only":True,"combine_storage":"unchanged WorkspaceManager ubatch/execution-lane + eager/graph domains","capture":"installed FP8 synchronous prepare, no external eager event","fallback":"original async BF16 before quant on unknown/micro rows","qualification":"CPU contracts only; four-rank async/DBO/lane/graph GPU gate pending"}
