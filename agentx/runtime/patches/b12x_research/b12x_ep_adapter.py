"""Inactive Task3 research overlay: MXFP4 W4A8 B12x + replicated-input EP.

Call install() explicitly before model construction. No weight formats are changed.
The parent runner owns GPU/service scheduling and must run the numerical probe first.
"""
from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

from vllm.model_executor.layers.fused_moe import b12x as _vllm_b12x
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Static, kMxfp8Dynamic,
)

_Base = getattr(_vllm_b12x.B12xExperts, '_task3_original_base', _vllm_b12x.B12xExperts)


@triton.jit
def _global_to_local_routes(
    global_ids, global_weights, expert_map, local_ids, local_weights,
    count, GLOBAL_E: tl.constexpr, LOCAL_E: tl.constexpr, BLOCK: tl.constexpr,
):
    slot = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    gid = tl.load(global_ids + slot, mask=slot < count, other=-1).to(tl.int64)
    valid_global = (slot < count) & (gid >= 0) & (gid < GLOBAL_E)
    lid = tl.load(expert_map + gid, mask=valid_global, other=-1).to(tl.int32)
    valid_local = valid_global & (lid >= 0) & (lid < LOCAL_E)
    weight = tl.load(global_weights + slot, mask=slot < count, other=0)
    tl.store(local_ids + slot, tl.where(valid_local, lid, -1), mask=slot < count)
    tl.store(local_weights + slot, tl.where(valid_local, weight, 0.0), mask=slot < count)


def remap_routes_into(ids, weights, expert_map, local_ids, local_weights, local_e):
    """Allocation-free translation; never renormalize local top-k weights."""
    if ids.numel():
        _global_to_local_routes[(triton.cdiv(ids.numel(), 256),)](
            ids, weights, expert_map, local_ids, local_weights, ids.numel(),
            expert_map.numel(), local_e, 256,
        )


def _align16(n):
    return (int(n) + 15) // 16 * 16


class Task3B12xEPExperts(_Base):
    """Use B12x's native invalid-route support after vLLM's AgRs gather."""

    _task3_original_base = _Base

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key):
        # The first integration deliberately excludes NVFP4, W4A16 and FP6.
        return (weight_key, activation_key) == (kMxfp4Static, kMxfp8Dynamic)

    @staticmethod
    def _supports_parallel_config(parallel):
        if not parallel.use_ep:
            return _Base._supports_parallel_config(parallel)
        return (
            parallel.tp_size == 1
            and parallel.dp_size == parallel.ep_size == 4
            and parallel.pcp_size == 1
            and parallel.sp_size == 1
            and parallel.all2all_backend == "allgather_reducescatter"
            and not parallel.enable_eplb
        )

    def process_weights_after_loading(self, layer):
        if self.moe_config.moe_parallel_config.use_ep:
            mapping = layer.expert_map
            if mapping is None or mapping.dtype != torch.int32 or mapping.ndim != 1:
                raise ValueError("B12x EP requires a one-dimensional int32 expert_map")
            if not mapping.is_contiguous():
                raise ValueError("B12x EP expert_map must be contiguous")
            local_e = int(layer.w13_weight.shape[0])
            values = mapping.detach().cpu().tolist()
            if any(x < -1 or x >= local_e for x in values):
                raise ValueError("B12x EP expert_map contains an invalid local ID")
            if sorted(x for x in values if x >= 0) != list(range(local_e)):
                raise ValueError("B12x EP requires every local expert exactly once")
            self._task3_map_ptr = mapping.data_ptr()
            self._task3_global_e = mapping.numel()
        super().process_weights_after_loading(layer)
        if self._quant_mode != "w4a8_mx":
            raise ValueError("Task3 EP overlay only qualifies official MXFP4 W4A8")
        if int(self._prepared().intermediate_size) % 128 != 0:
            raise ValueError("B12x EP excludes the unqualified compact N64 route-output path")

    def supports_expert_map(self):
        return True

    def workspace_shapes(self, M, N, K, topk, global_num_experts,
                         local_num_experts, expert_tokens_meta, activation):
        first, second, output = super().workspace_shapes(
            M, N, K, topk, global_num_experts, local_num_experts,
            expert_tokens_meta, activation,
        )
        if not self.moe_config.moe_parallel_config.use_ep:
            return first, second, output
        # Independent extra storage for IDs and weights after aligned kernel scratch.
        size = _align16(second[0] * self.moe_config.in_dtype.itemsize)
        size += _align16(M * topk * 4) * 2
        return first, (size // self.moe_config.in_dtype.itemsize,), output

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
              activation, global_num_experts, expert_map, a1q_scale, a2_scale,
              workspace13, workspace2, expert_tokens_meta,
              apply_router_weight_on_input):
        if not self.moe_config.moe_parallel_config.use_ep:
            return super().apply(
                output, hidden_states, w1, w2, topk_weights, topk_ids,
                activation, global_num_experts, expert_map, a1q_scale, a2_scale,
                workspace13, workspace2, expert_tokens_meta,
                apply_router_weight_on_input,
            )
        if expert_map is None or expert_map.data_ptr() != self._task3_map_ptr:
            raise ValueError("B12x EP expert_map owner changed after loading")
        if global_num_experts != self._task3_global_e:
            raise ValueError("B12x EP global expert count changed")
        if not topk_ids.is_contiguous() or not topk_weights.is_contiguous():
            raise ValueError("B12x EP routes must be contiguous")
        if topk_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("B12x EP route IDs must be int32 or int64")
        if topk_weights.dtype != torch.float32:
            raise TypeError("B12x EP route weights must be float32")
        if workspace2 is None:
            raise RuntimeError("B12x EP requires caller-owned workspace2")

        tokens, topk = map(int, topk_ids.shape)
        plan = self._plan(
            tokens=tokens, topk=topk, activation=activation,
            apply_router_weight_on_input=bool(apply_router_weight_on_input),
        )
        # The deterministic split-output path assumes every route is written.
        # Qualification here only covers the native zero-initialized atomic path.
        if plan.launch_plan.deterministic_output:
            raise ValueError("B12x EP requires deterministic_output=False")
        kernel_bytes = _vllm_b12x._b12x_scratch_nbytes(plan)
        route_bytes = _align16(tokens * topk * 4)
        raw = workspace2.view(-1).view(torch.uint8)
        offset = _align16(kernel_bytes)
        if raw.numel() < offset + 2 * route_bytes:
            raise ValueError("B12x EP remapping scratch capacity is insufficient")
        local_ids = raw[offset:offset + tokens * topk * 4].view(torch.int32).view(tokens, topk)
        offset += route_bytes
        local_weights = raw[offset:offset + tokens * topk * 4].view(torch.float32).view(tokens, topk)
        prepared = self._prepared()
        remap_routes_into(
            topk_ids, topk_weights, expert_map, local_ids, local_weights,
            int(prepared.num_experts),
        )
        # Kernel counts/executes only IDs in [0, local E). Nonlocal routes stay -1.
        # It returns a weighted local partial; NaiveDPEP owns reduce-scatter.
        super().apply(
            output, hidden_states, w1, w2, local_weights, local_ids,
            activation, global_num_experts, None, a1q_scale, a2_scale,
            workspace13, raw[:kernel_bytes], expert_tokens_meta,
            apply_router_weight_on_input,
        )


def install():
    """Opt-in, process-local registration. Does not touch installed source files."""
    if os.environ.get("TASK3_ENABLE_B12X_EP_RESEARCH") != "1":
        raise RuntimeError("Set TASK3_ENABLE_B12X_EP_RESEARCH=1 to explicitly opt in")
    if getattr(_vllm_b12x.B12xExperts, "_task3_ep_research", False):
        return
    Task3B12xEPExperts._task3_ep_research = True
    _vllm_b12x.B12xExperts = Task3B12xEPExperts
