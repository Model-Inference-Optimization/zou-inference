"""Task7 B12X TP4/DP1 EP4 candidate: local-expert route projection plus graph-safe native execution.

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
    if ids.ndim != 2 or weights.shape != ids.shape:
        raise ValueError("Routes must be equal-shape [tokens, topk] tensors")
    if local_ids.shape != ids.shape or local_weights.shape != weights.shape:
        raise ValueError("Caller-owned local routes must match input shapes")
    if ids.dtype not in (torch.int32, torch.int64) or local_ids.dtype != torch.int32:
        raise TypeError("Input IDs must be int32/int64 and local IDs int32")
    if weights.dtype != torch.float32 or local_weights.dtype != torch.float32:
        raise TypeError("B12X route weights must be float32")
    if expert_map.ndim != 1 or expert_map.dtype != torch.int32:
        raise TypeError("Expert map must be a one-dimensional int32 tensor")
    tensors = (ids, weights, expert_map, local_ids, local_weights)
    if not all(x.is_contiguous() for x in tensors):
        raise ValueError("All route storage must be contiguous")
    if not all(x.device == ids.device for x in tensors) or ids.device.type != "cuda":
        raise ValueError("All route storage must reside on the same CUDA device")
    if int(local_e) <= 0 or int(local_e) > expert_map.numel():
        raise ValueError("Invalid local expert count")
    if ids.numel():
        _global_to_local_routes[(triton.cdiv(ids.numel(), 256),)](
            ids, weights, expert_map, local_ids, local_weights, ids.numel(),
            expert_map.numel(), local_e, 256,
        )


def _align16(n):
    return (int(n) + 15) // 16 * 16


class Task7B12xTP4EPExperts(_Base):
    """Use B12x's native invalid-route support on replicated TP4 inputs before the native TP all-reduce."""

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
            and parallel.dp_size == 1
            and parallel.ep_size == 4
            and not parallel.use_all2all_kernels
            and parallel.pcp_size == 1
            and parallel.sp_size == 1
            and parallel.all2all_backend == "allgather_reducescatter"
            and not parallel.enable_eplb
        )

    def _set_expert_map(self, mapping, local_e, *, production):
        if mapping is None or mapping.dtype != torch.int32 or mapping.ndim != 1:
            raise ValueError("B12X EP requires a one-dimensional int32 expert_map")
        if not mapping.is_contiguous():
            raise ValueError("B12X EP expert_map must be contiguous")
        if production and (mapping.numel() != 256 or local_e != 64):
            raise ValueError("Production EP v2 is scoped to global E256 / local E64")
        if mapping.numel() != 4 * local_e:
            raise ValueError("Expert map must partition equally across four EP ranks")
        # Runs only before capture; no device-to-host copy on the execution path.
        values = mapping.detach().cpu().tolist()
        if any(x < -1 or x >= local_e for x in values):
            raise ValueError("Expert map contains an out-of-range local ID")
        if sorted(x for x in values if x >= 0) != list(range(local_e)):
            raise ValueError("Expert map must contain every local expert exactly once")
        self._task3_map_ptr = mapping.data_ptr()
        self._task3_global_e = mapping.numel()
        self._task3_local_e = local_e

    def _plan(self, *, tokens, topk, activation, apply_router_weight_on_input=False):
        if not self.moe_config.moe_parallel_config.use_ep:
            return super()._plan(tokens=tokens, topk=topk, activation=activation,
                                 apply_router_weight_on_input=apply_router_weight_on_input)
        if apply_router_weight_on_input:
            raise ValueError("EP v2 only supports router weighting after expert computation")
        key = (max(int(tokens), 1), int(topk), activation, False)
        if key in self._plans:
            return self._plans[key]
        if _vllm_b12x._is_current_stream_capturing():
            raise RuntimeError("EP v2 execution plan must be created before CUDA capture")
        fused_moe = _vllm_b12x._require_b12x_fused_moe()
        prepared = self._prepared()
        limit, alpha, beta = self._swiglu_params(activation)
        # Missing nonlocal routes must not expose unwritten route-output scratch.
        # Atomic native execution clears the full output domain before scatter.
        plan = fused_moe.plan(fused_moe.Caps(
            max_tokens=key[0], num_topk=key[1], device=prepared.w1_fp4.device,
            weight_plan=prepared.plan, core_token_counts=(key[0],), route_num_experts=0,
            quant_mode=self._quant_mode, apply_router_weight_on_input=False,
            swiglu_limit=limit, swiglu_alpha=alpha, swiglu_beta=beta,
            deterministic_output=False, frozen=True,
        ))
        self._plans[key] = plan
        return plan

    def process_weights_after_loading(self, layer):
        if self.moe_config.moe_parallel_config.use_ep:
            self._set_expert_map(layer.expert_map, int(layer.w13_weight.shape[0]),
                                 production=True)
        from vllm.config import get_current_vllm_config
        config=get_current_vllm_config()
        par=config.parallel_config
        if not (par.tensor_parallel_size==4 and par.data_parallel_size==1
                and par.pipeline_parallel_size==1 and par.prefill_context_parallel_size==1
                and par.decode_context_parallel_size==1 and par.enable_expert_parallel
                and not par.enable_dbo and not par.enable_eplb
                and config.model_config.hf_text_config.model_type=='deepseek_v4'):
            raise RuntimeError('TP4 EP candidate requires actual TP4DP1PP1PCP1DCP1, DeepSeekV4, noDBO/EPLB')
        super().process_weights_after_loading(layer)
        if self._quant_mode != "w4a8_mx":
            raise ValueError("Task7 EP overlay only qualifies official MXFP4 W4A8")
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

        if topk_ids.ndim != 2 or topk_weights.shape != topk_ids.shape:
            raise ValueError("B12X EP routes must be [tokens, topk] with equal shapes")
        tokens, topk = map(int, topk_ids.shape)
        if hidden_states.ndim != 2 or hidden_states.shape != output.shape:
            raise ValueError("B12X EP requires matching [tokens, hidden] input/output")
        if tokens != hidden_states.shape[0] or topk != self.moe_config.experts_per_token:
            raise ValueError("B12X EP route dimensions do not match the MoE configuration")
        if hidden_states.dtype != self.moe_config.in_dtype or output.dtype != hidden_states.dtype:
            raise TypeError("B12X EP input and output dtype must match configuration")
        if hidden_states.device != expert_map.device or output.device != hidden_states.device:
            raise ValueError("B12X EP input, output and map must share one CUDA device")
        if not hidden_states.is_contiguous() or not output.is_contiguous() or not workspace2.is_contiguous():
            raise ValueError("B12X EP activation, output and scratch must be contiguous")
        if not tokens:
            return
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
        if not getattr(self,'_prose_logged_apply',False) and not _vllm_b12x._is_current_stream_capturing():
            import sys
            print(f'[prose-tp4-ep] apply ep_rank={self.moe_config.moe_parallel_config.ep_rank} localE={int(prepared.num_experts)} I={int(prepared.intermediate_size)} M={tokens} native_no_gather=1',file=sys.stderr,flush=True)
            self._prose_logged_apply=True
        # Kernel counts/executes only IDs in [0, local E). Nonlocal routes stay -1.
        # It returns a weighted local partial; native MoERunner owns the single TP all-reduce; do not reduce here.
        super().apply(
            output, hidden_states, w1, w2, local_weights, local_ids,
            activation, global_num_experts, None, a1q_scale, a2_scale,
            workspace13, raw[:kernel_bytes], expert_tokens_meta,
            apply_router_weight_on_input,
        )


def install():
    """Opt-in, process-local registration. Does not touch installed source files."""
    if os.environ.get("PROSE_ENABLE_B12X_TP4_EP") != "1":
        raise RuntimeError("Set PROSE_ENABLE_B12X_TP4_EP=1 to explicitly opt in")
    if getattr(_vllm_b12x.B12xExperts, "_task7_tp4_ep_research_v2", False):
        return
    Task7B12xTP4EPExperts._task7_tp4_ep_research = True
    Task7B12xTP4EPExperts._task7_tp4_ep_research_v2 = True
    _vllm_b12x.B12xExperts = Task7B12xTP4EPExperts


def make_numerical_test_experts(prepared, expert_map, *, topk=6):
    """Construct a real vLLM Experts instance around synthetic prepared weights.

    This bypasses checkpoint loading only, not the actual v2 apply or workspace
    path. Production registration continues to require E256/local64.
    """
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig, FusedMoEQuantConfig,
        FusedMoEQuantDesc, RoutingMethodType,
    )
    local_e = int(prepared.num_experts)
    rank = int(os.environ.get("RANK", "0"))
    parallel = FusedMoEParallelConfig(
        tp_size=1, pcp_size=1, dp_size=1, ep_size=4,
        tp_rank=0, pcp_rank=0, dp_rank=0, ep_rank=rank, sp_size=1,
        use_ep=True, all2all_backend="allgather_reducescatter", enable_eplb=False,
    )
    config = FusedMoEConfig(
        num_experts=expert_map.numel(), num_logical_experts=expert_map.numel(),
        experts_per_token=int(topk), num_local_experts=local_e,
        hidden_dim=int(prepared.hidden_size), intermediate_size=int(prepared.intermediate_size),
        activation=MoEActivation.SILU, device=prepared.w1_fp4.device,
        routing_method=RoutingMethodType.DeepseekV4, moe_parallel_config=parallel,
        in_dtype=torch.bfloat16, router_logits_dtype=torch.float32,
    )
    quant = FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(dtype="mxfp8"),
        _a2=FusedMoEQuantDesc(dtype="mxfp8"),
        _w1=FusedMoEQuantDesc(dtype="mxfp4"),
        _w2=FusedMoEQuantDesc(dtype="mxfp4"),
    )
    obj = Task7B12xTP4EPExperts(config, quant)
    obj._prepared_experts = prepared
    obj._set_expert_map(expert_map, local_e, production=False)
    return obj
