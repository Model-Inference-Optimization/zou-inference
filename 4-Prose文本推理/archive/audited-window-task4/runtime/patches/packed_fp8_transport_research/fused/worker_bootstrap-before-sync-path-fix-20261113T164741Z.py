"""Fresh-worker packet integration; inert unless explicitly selected.

Install AFTER the reviewed source-FP8 entry and async bridge, before model load.
No DBO requirement. Capture uses the same-stream packet path. Python dispatch is
captured into CUDA graphs, so changing an environment flag cannot hot-switch an
already captured graph; use a fresh worker for A/B.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import replace
import os
import sys

_STATE = None
COUNTERS = Counter()


def selected_rows(text=None):
    text = os.environ.get("TASK3_PACKED_FP8_FUSED_ROWS", "128,512") if text is None else text
    rows = frozenset(int(v) for v in text.split(",") if v.strip())
    if not rows or any(v <= 0 or v > 512 for v in rows):
        raise ValueError("Explicit positive decode global rows <=512 required")
    return rows


def want_packet(metadata, expert_map, dispatch_gate, rows):
    sizes = None if metadata is None else metadata.get_chunk_sizes_across_dp_rank()
    if sizes is None:
        return False
    total = sum(int(n) for n in sizes)
    return total in rows and dispatch_gate(expert_map, total)


def packet_fields(group, packet, local_rows, sequence_parallel, layout):
    manager = group.device_communicator.all2all_manager
    comm_group = manager._get_comm_group(sequence_parallel)
    sizes = manager._get_sizes(local_rows, comm_group)
    gathered = comm_group.all_gatherv(packet, dim=0, sizes=sizes)
    return layout.views(gathered)


def result_tuple(fields):
    q, scales, weights, ids = fields
    return q, scales, None, ids, weights


def make_prepare(original, overlay, producer, layout_cls, dispatch_gate,
                 get_forward_context, rows):
    def prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                apply_router_weight_on_input, quant_config, defer_input_quant=False):
        if (not defer_input_quant or not want_packet(
                get_forward_context().dp_metadata, expert_map, dispatch_gate, rows)):
            return original(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                            apply_router_weight_on_input, quant_config, defer_input_quant)
        if apply_router_weight_on_input or self._lora_context is not None:
            raise ValueError("Packet path excludes input router weighting and LoRA")
        if num_experts != 256 or expert_map is None or expert_map.numel() != 256:
            raise ValueError("Packet path requires loaded E256 expert partition")
        packet = producer.quantize_packet(a1, topk_weights, topk_ids)
        layout = layout_cls.make(a1.shape[1], topk_weights.shape[1], topk_ids.element_size())
        group = overlay._ensure_agrs(self)
        with self._comm_region():
            fields = packet_fields(group, packet, a1.shape[0], self.is_sequence_parallel, layout)
        COUNTERS["sync_packet_python_calls_not_replays"] += 1
        return result_tuple(fields)
    return prepare


def make_prepare_async(original, sync_prepare, overlay, producer, layout_cls,
                       dispatch_gate, get_forward_context, rows):
    def prepare_async(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                      apply_router_weight_on_input, quant_config, defer_input_quant=False):
        if (not defer_input_quant or not want_packet(
                get_forward_context().dp_metadata, expert_map, dispatch_gate, rows)):
            return original(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                            apply_router_weight_on_input, quant_config, defer_input_quant)
        if apply_router_weight_on_input or self._lora_context is not None:
            raise ValueError("Packet async excludes input router weighting and LoRA")
        if num_experts != 256 or expert_map is None or expert_map.numel() != 256:
            raise ValueError("Packet async requires loaded E256 partition")
        if overlay._B.torch.cuda.is_current_stream_capturing():
            result = sync_prepare(self, a1, topk_weights, topk_ids, num_experts,
                                  expert_map, False, quant_config, defer_input_quant)
            return None, lambda: result
        group = overlay._ensure_agrs(self)
        packet = producer.quantize_packet(a1, topk_weights, topk_ids)
        layout = layout_cls.make(a1.shape[1], topk_weights.shape[1], topk_ids.element_size())
        receipt = overlay._enqueue(
            lambda: packet_fields(group, packet, a1.shape[0], self.is_sequence_parallel, layout),
            (a1, topk_weights, topk_ids, packet), a1.device)
        COUNTERS["eager_packet_python_calls_not_replays"] += 1
        def receive():
            return result_tuple(receipt.receive())
        return overlay._callbacks(receipt, receive)
    return prepare_async


def snapshot():
    return {"installed": _STATE is not None,
            "configuration": _STATE,
            "python_dispatch_counts_not_graph_replays": dict(COUNTERS),
            "hot_switch_supported": False,
            "why_no_hot_switch": "CUDA graphs retain captured packet/native operations",
            "full_model_qualified": False}


def install():
    global _STATE
    if os.environ.get("TASK3_PACKED_FP8_FUSED") != "1":
        return {"installed": False, "reason": "default_off"}
    if _STATE is not None:
        raise RuntimeError("Packet integration must be selected once per fresh worker")
    if os.environ.get("TASK3_AGRS_GRAPH_OVERLAP") == "1":
        raise RuntimeError("Packet same-stream capture does not qualify graph-overlap transport")
    import torch
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as naive
    from b12x_ep_adapter_v2 import _vllm_b12x
    from . import source_quant_packet as producer
    from .packet_layout import PacketLayout, validate_views
    from .packet_impl import run_prequant as execute
    cls = naive.MoEPrepareAndFinalizeNaiveDPEPModular
    entry = sys.modules.get(cls.prepare.__module__)
    bridge = sys.modules.get(cls.prepare_async.__module__)
    overlay = sys.modules.get("task3_agrs_async_nightly")
    if (entry is None or not getattr(entry, "_INSTALLED", False)
            or not hasattr(entry, "dispatch_uses_fp8")
            or bridge is None or not getattr(bridge, "_INSTALLED", False)
            or overlay is None or not getattr(overlay, "_INSTALLED", False)):
        raise RuntimeError("Install reviewed FP8 entry, actual async bridge and nightly overlay first")
    if not getattr(cls.prepare_async, "_task3_fp8_async_bridge", False):
        raise RuntimeError("Unexpected async prepare overlay")
    original_experts = _vllm_b12x.B12xExperts
    if not getattr(original_experts, "_task3_agrs_fp8", False):
        raise RuntimeError("Actual expert class must retain source-FP8 ABI")
    rows = selected_rows()
    finalize, allocate = cls.finalize_async, cls._allocate_combine_input
    original_prepare, original_async = cls.prepare, cls.prepare_async
    def run_fields(plan, scratch, q, scales, weights, ids, prepared, output, expert_map):
        from b12x.moe import fused_moe
        validate_views(q, scales, weights, ids)
        binding = fused_moe.bind(plan, scratch=scratch, a=output, experts=prepared,
                                topk_weights=weights, topk_ids=ids, output=output,
                                input_scales_static=True)
        if binding.topk_weights.data_ptr() != weights.data_ptr() or binding.topk_ids.data_ptr() != ids.data_ptr():
            raise RuntimeError("Binding copied packet routing fields")
        return execute(binding=replace(binding, a=q), task3_input_scales=scales,
                       task3_expert_map=expert_map)
    class PacketExperts(original_experts):
        _task3_packet_fp8_fused = True
        def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
                  activation, global_num_experts, expert_map, a1q_scale, a2_scale,
                  workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
            if hidden_states.dtype != torch.uint8 or hidden_states.is_contiguous():
                return super().apply(output, hidden_states, w1, w2, topk_weights,
                    topk_ids, activation, global_num_experts, expert_map, a1q_scale,
                    a2_scale, workspace13, workspace2, expert_tokens_meta,
                    apply_router_weight_on_input)
            if (apply_router_weight_on_input or global_num_experts != 256 or
                    expert_map is None or expert_map.data_ptr() != self._task3_map_ptr):
                raise ValueError("Packet expert partition or weighting mismatch")
            if hidden_states.shape[0] not in rows:
                raise ValueError("Packet rows outside selected global envelope")
            plan = self._plan(tokens=hidden_states.shape[0], topk=topk_ids.shape[1],
                              activation=activation, apply_router_weight_on_input=False)
            if plan.launch_plan.implementation != "dynamic":
                raise RuntimeError("Packet prepare selected a non-dynamic plan")
            if output.dtype != torch.bfloat16 or output.shape != hidden_states.shape:
                raise ValueError("Packet output must retain native BF16 geometry")
            COUNTERS["expert_packet_python_calls_not_replays"] += 1
            return run_fields(plan, _vllm_b12x._workspace_as_b12x_scratch(workspace2, plan),
                              hidden_states, a1q_scale, topk_weights, topk_ids,
                              self._prepared(), output, expert_map)
        @torch.inference_mode()
        def warmup_launches(self, layer, *, token_counts):
            count = super().warmup_launches(layer, token_counts=token_counts)
            prepared = self._prepared()
            if (prepared.hidden_size, prepared.intermediate_size, prepared.num_experts) != (4096, 2048, 64):
                raise ValueError("Packet candidate geometry differs from qualified MoE")
            device, mapping = prepared.w1_fp4.device, layer.expert_map
            owned = torch.tensor([i for i, v in enumerate(mapping.detach().cpu().tolist()) if v >= 0],
                                 dtype=torch.int32, device=device)
            for n in sorted(rows):
                plan = self._plan(tokens=n, topk=6, activation=layer.activation,
                                  apply_router_weight_on_input=False)
                if plan.launch_plan.implementation != "dynamic":
                    continue
                a = torch.zeros((n, 4096), dtype=torch.bfloat16, device=device)
                w = torch.full((n, 6), 1 / 6, dtype=torch.float32, device=device)
                scratch = torch.empty((_vllm_b12x._b12x_scratch_nbytes(plan),), dtype=torch.uint8, device=device)
                out = torch.empty_like(a)
                for dtype in (torch.int32, torch.int64):
                    ids = owned[torch.arange(6, device=device)].to(dtype).expand(n, -1).contiguous()
                    packet = producer.quantize_packet(a, w, ids)
                    q, scales, weights, route_ids = PacketLayout.make(4096, 6, ids.element_size()).views(packet)
                    run_fields(plan, scratch, q, scales, weights, route_ids, prepared, out, mapping)
                    count += 1
            return count
    cls.prepare = make_prepare(original_prepare, overlay, producer, PacketLayout,
                               entry.dispatch_uses_fp8, get_forward_context, rows)
    cls.prepare_async = make_prepare_async(original_async, cls.prepare, overlay, producer,
                        PacketLayout, entry.dispatch_uses_fp8, get_forward_context, rows)
    _vllm_b12x.B12xExperts = PacketExperts
    if cls.finalize_async is not finalize or cls._allocate_combine_input is not allocate:
        raise RuntimeError("Packet integration changed BF16 finalization or storage")
    _STATE = {"global_rows": sorted(rows), "DBO_required": False,
              "capture": "same stream; packet operations captured",
              "unknown_or_mixed_rows": "original FP8/native prepare before packet quantization",
              "combine": "original BF16 RS and lane/domain storage unchanged",
              "install_before_model_load": True,
              "GPU_operator_qualified": False}
    return snapshot()
