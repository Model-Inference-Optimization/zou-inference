"""Opt-in graph-only AgRs overlap; install last in a NEW task3 worker.

Existing eager paths and original adapters are left intact. Graph receipts
contain only capture-local events; persistent graph buffers never retain events.
Four-rank CUDA graph qualification is required before service use.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import sys
from threading import get_ident

_INSTALLED = None


@dataclass
class GraphReceipt:
    overlay: object
    result: object
    caller: object
    ready: object
    done: object
    keepalive: object
    joined: bool = False

    def yield_hook(self):
        # Hand control to the next lane; do not block its compute on our AG/RS.
        return None

    def receive(self):
        if not self.joined:
            self.caller.wait_event(self.done)
            self.joined = True
        self.overlay._record_tree(self.result, self.caller)
        return self.result


class GraphOverlap:
    def __init__(self, overlay, previous_prepare, previous_finalize, *,
                 quantize=None, dispatch_gate=None, get_forward_context=None):
        self.overlay = overlay
        self.previous_prepare = previous_prepare
        self.previous_finalize = previous_finalize
        self.quantize = quantize
        self.dispatch_gate = dispatch_gate
        self.get_forward_context = get_forward_context
        flags = [x is not None for x in (quantize, dispatch_gate, get_forward_context)]
        if any(flags) and not all(flags):
            raise ValueError("FP8 quantizer, gate and context must be supplied together")

    def active(self):
        b = self.overlay._B
        return b.torch.cuda.is_current_stream_capturing() and b.ub.dbo_enabled()

    def enqueue(self, operation, inputs):
        o = self.overlay
        b = o._B
        if not self.active():
            raise RuntimeError("Graph enqueue requires an active DBO capture")
        caller = b.current_stream()
        idx = b.ub._THREAD_ID_TO_CONTEXT[get_ident()]
        context = b.ub._CURRENT_CONTEXTS[idx]
        if caller != context.compute_stream:
            raise RuntimeError("Graph AgRs must enter from the DBO compute stream")
        # Events are new for this operation and recorded INSIDE this capture.
        # No query/synchronize/wait on an earlier eager event occurs.
        ready, done = b.torch.cuda.Event(), b.torch.cuda.Event()
        ready.record(caller)
        b.ub.dbo_switch_to_comm()
        try:
            comm = b.current_stream()
            comm.wait_event(ready)  # Fork comm into this capture.
            o._record_tree(inputs, comm)
            result = operation()
            done.record(comm)
        finally:
            b.ub.dbo_switch_to_compute()
        return GraphReceipt(o, result, caller, ready, done, inputs)

    def prepare(self, instance, a1, topk_weights, topk_ids, num_experts,
                expert_map, apply_router_weight_on_input, quant_config,
                defer_input_quant=False):
        o = self.overlay
        args = (instance, a1, topk_weights, topk_ids, num_experts, expert_map,
                apply_router_weight_on_input, quant_config, defer_input_quant)
        if not self.active():
            return self.previous_prepare(*args)
        group = o._ensure_agrs(instance)
        fp8 = False
        if self.quantize is not None and defer_input_quant:
            if apply_router_weight_on_input or instance._lora_context is not None:
                raise ValueError("FP8 graph dispatch excludes input weighting and LoRA")
            if expert_map is None or num_experts != 256 or expert_map.numel() != 256:
                raise ValueError("FP8 graph dispatch requires official global E256")
            metadata = self.get_forward_context().dp_metadata
            sizes = None if metadata is None else metadata.get_chunk_sizes_across_dp_rank()
            rows = None if sizes is None else sum(int(n) for n in sizes)
            fp8 = rows is not None and self.dispatch_gate(expert_map, rows)
        if fp8:
            payload, scale = self.quantize(a1)
            receipt = self.enqueue(
                lambda: group.dispatch(payload, topk_weights, topk_ids,
                    is_sequence_parallel=instance.is_sequence_parallel,
                    extra_tensors=[scale]),
                (a1, payload, scale, topk_weights, topk_ids))
            def receive():
                gathered, weights, ids, extras = receipt.receive()
                if len(extras) != 1:
                    raise ValueError("Expected one gathered FP8 UE8M0 scale tensor")
                return gathered, extras[0], None, ids, weights
        else:
            if apply_router_weight_on_input:
                if topk_ids.shape[1] != 1:
                    raise ValueError("Input router weighting requires topk=1")
                a1 = a1 * topk_weights.to(a1.dtype)
            payload, scales, original_scale = o._B.naive._quantize_and_setup_dispatch(
                a1, quant_config, defer_input_quant)
            receipt = self.enqueue(
                lambda: group.dispatch(payload, topk_weights, topk_ids,
                    is_sequence_parallel=instance.is_sequence_parallel,
                    extra_tensors=scales),
                (a1, payload, scales, original_scale, topk_weights, topk_ids))
            def receive():
                result = receipt.receive()
                if scales is None:
                    gathered, weights, ids = result
                    scale = original_scale
                else:
                    gathered, weights, ids, gathered_scales = result
                    scale = o._B.naive._unwrap_scale_and_prepare_for_moe(
                        gathered_scales, quant_config)
                return gathered, scale, None, ids, weights
        # Existing callback helper suppresses handoff when the final peer exits.
        return o._callbacks(receipt, receive)

    def finalize(self, instance, output, fused_expert_output, topk_weights,
                 topk_ids, apply_router_weight_on_input, weight_and_reduce_impl):
        o = self.overlay
        args = (instance, output, fused_expert_output, topk_weights, topk_ids,
                apply_router_weight_on_input, weight_and_reduce_impl)
        if not self.active():
            return self.previous_finalize(*args)
        group = o._ensure_agrs(instance)
        naive = o._B.naive
        if isinstance(weight_and_reduce_impl, naive.TopKWeightAndReduceDelegate):
            weight_and_reduce_impl = naive.TopKWeightAndReduceContiguous()
        shape = (topk_ids.shape[0], fused_expert_output.shape[-1])
        storage = o._combine_storage(shape, fused_expert_output.dtype,
            fused_expert_output.device, instance._task3_agrs_capacity_rows)
        if storage.last_done is not None:
            raise RuntimeError("Graph buffer contains an external completion event")
        out = weight_and_reduce_impl.apply(
            output=storage.tensor[:shape[0]],
            fused_expert_output=fused_expert_output,
            topk_weights=topk_weights, topk_ids=topk_ids,
            apply_router_weight_on_input=apply_router_weight_on_input)
        receipt = self.enqueue(
            lambda: group.combine_into_output(out, output,
                is_sequence_parallel=instance.is_sequence_parallel),
            (out, output, fused_expert_output, topk_ids, topk_weights, storage.tensor))
        # Never assign receipt.done to storage.last_done. receiver inserts the
        # capture-local join before the lane can reuse its combine buffer.
        def receive():
            receipt.receive()
            return None
        return o._callbacks(receipt, receive)


def install(overlay=None):
    global _INSTALLED
    if os.environ.get("TASK3_AGRS_GRAPH_OVERLAP") != "1":
        raise RuntimeError("Explicit TASK3_AGRS_GRAPH_OVERLAP=1 required")
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as naive
    cls = naive.MoEPrepareAndFinalizeNaiveDPEPModular
    if _INSTALLED is not None:
        if not getattr(cls.prepare_async, "_task3_graph_overlap", False):
            raise RuntimeError("Installed graph wrapper was replaced")
        return metadata()
    overlay = overlay or sys.modules.get("task3_agrs_async_nightly")
    if overlay is None or not overlay._INSTALLED:
        raise RuntimeError("Install the pinned nightly async overlay first")
    if cls.finalize_async is not overlay._finalize_async:
        raise RuntimeError("Unexpected finalize wrapper: install this graph wrapper last")
    previous = cls.prepare_async
    fp8_bridge = getattr(previous, "_task3_fp8_async_bridge", False)
    if previous is not overlay._prepare_async and not fp8_bridge:
        raise RuntimeError("Unknown prepare wrapper: rebase the graph integration")
    kwargs = {}
    if fp8_bridge:
        entry = sys.modules.get(cls.prepare.__module__)
        if entry is None or not getattr(entry, "_INSTALLED", False):
            raise RuntimeError("FP8 bridge requires its installed FP8 entry")
        if not getattr(entry._EXPERTS, "_task3_agrs_fp8", False):
            raise RuntimeError("FP8 consumer does not match graph dispatch")
        from source_quant import quantize
        from vllm.forward_context import get_forward_context
        kwargs = dict(quantize=quantize, dispatch_gate=entry.dispatch_uses_fp8,
                      get_forward_context=get_forward_context)
    elif hasattr(sys.modules.get(cls.prepare.__module__), "dispatch_uses_fp8"):
        raise RuntimeError("Install the FP8 async bridge before the graph wrapper")
    adapter = GraphOverlap(overlay, previous, cls.finalize_async, **kwargs)
    def prepare_async(instance, *args, **kwargs):
        return adapter.prepare(instance, *args, **kwargs)
    def finalize_async(instance, *args, **kwargs):
        return adapter.finalize(instance, *args, **kwargs)
    prepare_async._task3_graph_overlap = True
    finalize_async._task3_graph_overlap = True
    cls.prepare_async, cls.finalize_async = prepare_async, finalize_async
    _INSTALLED = adapter
    return metadata()


def metadata():
    p = Path(__file__).resolve()
    return {"candidate": "capture-local AgRs compute/communication overlap",
            "file": str(p), "sha256": sha256(p.read_bytes()).hexdigest(),
            "eager_path": "unchanged previous async adapter",
            "graph_path": "compute ready -> comm AG/RS -> own compute receiver join",
            "fp8_graph_dispatch": bool(_INSTALLED and _INSTALLED.quantize),
            "storage": "existing graph/eager and workspace lane partitioning",
            "qualification": "CPU contract only; four-rank CUDA graph and model gates pending"}
