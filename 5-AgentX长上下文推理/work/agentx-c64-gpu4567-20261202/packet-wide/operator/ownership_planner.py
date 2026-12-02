"""Task3 opt-in EP-aware B12X launch planning, without reducing capacities.

The replicated-input AgRs EP adapter masks remote routes.  B12X's native
heuristic nevertheless divides *all* M*topk slots by local E.  Select the MMA
tile using expected owned routes, but construct the actual plan with the full
route capacity.  Skew can change performance; it cannot truncate valid routes.

No package files, environment variables, weights, quantizers, or reduction
precision are changed.  Install only on the Task3 experimental Experts class.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace


STRATEGIES = ("native", "ownership", "m16", "m32", "direct")


@dataclass(frozen=True)
class OwnershipDecision:
    strategy: str
    tokens: int
    topk: int
    global_experts: int
    local_experts: int
    full_route_capacity: int
    expected_local_routes: int
    native_backend: str
    native_tile_m: int | None
    selected_backend: str
    selected_tile_m: int | None
    selected_route_mode: str | None

    def to_dict(self):
        return asdict(self)


def choose_config(query, *, global_experts: int, device=None, strategy="ownership"):
    """Return (validated launch config, decision) for a real B12X query.

    ``query`` describes the real full-capacity invocation.  A density proxy is
    passed only to the tile selector; the ABI, query, histograms, queues, and
    scratch capacities all continue to describe the real invocation.
    """
    from b12x.moe.fused_moe import _impl
    from b12x.moe.fused_moe._tuning import validate_moe_decode_config

    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    if strategy != "native" and _impl._dynamic_tile_mn_override() is not None:
        raise ValueError("remove process B12X_DYNAMIC_TILE_MN before ownership planning")
    global_experts, local_e = int(global_experts), int(query.num_experts)
    if not (global_experts >= local_e > 0 and global_experts % local_e == 0):
        raise ValueError("expected a complete, equally sized EP expert shard")
    if query.routed_rows != query.num_tokens * query.top_k:
        raise ValueError("query must retain the full M*topk route capacity")
    if not (
        query.quant_mode == "w4a8_mx"
        and query.source_format == "fp4_e8m0_k32"
        and query.activation == "silu"
        and query.io_dtype == "bfloat16"
        and query.hidden_size % 256 == 0
        and query.intermediate_size % 128 == 0
        and query.deterministic_output
        and not query.apply_router_weight_on_input
        and not query.collect_activation_amax
    ):
        raise ValueError("reentry requires deterministic aligned MXFP4/A8 SiLU")

    # Only static hardware metadata is needed here; GPU allocation is not.
    device = device or SimpleNamespace(compute_capability=(12, 0), sm_count=0)
    native = _impl._heuristic_moe_decode_config(query, device)
    expected = (query.routed_rows * local_e + global_experts - 1) // global_experts
    # Keep ownership density as diagnostics, never reduce actual capacity.
    # First deterministic reentry admits sourceM128 grouped only; former
    # M16/M32 monolithic and micro paths are not silently enabled.
    if strategy != "ownership":
        raise ValueError("Deterministic reentry uses ownership profile only")
    selected = replace(native, backend="dynamic", route_planner="internal",
        max_active_clusters=None, dynamic_tile_m=128,
        dynamic_route_mode="grouped", w4a16_route_mode=None)
    validate_moe_decode_config(query, selected, device)
    decision = OwnershipDecision(
        strategy, query.num_tokens, query.top_k, global_experts, local_e,
        query.routed_rows, expected, native.backend, native.dynamic_tile_m,
        selected.backend, selected.dynamic_tile_m, selected.dynamic_route_mode,
    )
    return selected, decision


def _query_for_caps(caps):
    """Mirror the installed B12X Caps query; no capacity or precision changes."""
    from b12x.moe.fused_moe._tuning import MoeDecodeQuery
    from b12x.moe.fused_moe._preparation import _codec_scalar, _control_snapshot
    w = caps.weight_plan
    return MoeDecodeQuery(
        quant_mode=caps.quant_mode, quant_modes=tuple(sorted(w.quant_modes)),
        source_format=w.source_format, activation=w.activation, io_dtype=w.io_dtype,
        num_experts=w.num_experts, hidden_size=w.hidden_size,
        intermediate_size=w.intermediate_size, top_k=caps.num_topk,
        num_tokens=caps.max_tokens, routed_rows=caps.max_tokens * caps.num_topk,
        route_num_experts=caps.route_num_experts,
        route_logits_dtype=None if caps.route_logits_dtype is None else str(caps.route_logits_dtype).removeprefix("torch."),
        apply_router_weight_on_input=caps.apply_router_weight_on_input,
        collect_activation_amax=caps.collect_activation_amax,
        deterministic_output=caps.deterministic_output,
        swiglu_limit=_codec_scalar(caps.swiglu_limit),
        swiglu_alpha=_codec_scalar(caps.swiglu_alpha),
        swiglu_beta=_codec_scalar(caps.swiglu_beta), w13_layout=w.w13_layout,
        weight_layouts=tuple(sorted(x.value for x in w.weight_layouts)),
        w4a16_weight_layout=w.w4a16_weight_layout,
        w4a16_scale_format=w.w4a16_scale_format,
        w4a16_block_size_m=caps.w4a16_block_size_m,
        fast_math=caps.w4a16_fast_math, numerical_recipe=None,
        controls=_control_snapshot(),
    )


def make_caps(base_caps, *, global_experts: int, strategy="ownership"):
    """Replace only decode_config in real Caps; return (Caps, decision)."""
    from b12x.preparation import detect_device
    query = _query_for_caps(base_caps)
    config, decision = choose_config(
        query, global_experts=global_experts,
        device=detect_device(base_caps.device).identity, strategy=strategy,
    )
    changed = replace(base_caps, decode_config=config)
    # Full capacity is essential even if one owner receives every token.
    assert changed.max_tokens == base_caps.max_tokens
    assert changed.num_topk == base_caps.num_topk
    assert changed.weight_plan is base_caps.weight_plan
    return changed, decision


def install_on_expert_class(cls, *, global_experts=256, strategy="ownership"):
    """Explicit process-local integration into a Task3 EP Experts subclass.

    Call before creating any Experts instance or compiling/capturing plans.
    Calls on non-EP instances retain the original method.  Cached plans are
    separate per instance and include the strategy/ownership key.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    if not getattr(cls, "_task3_ep_research", False) and "Task3" not in cls.__name__:
        raise ValueError("install only on the explicit Task3 experimental class")
    signature = (int(global_experts), strategy)
    if "_task3_owner_planner_install" in cls.__dict__:
        if cls.__dict__["_task3_owner_planner_install"] != signature:
            raise RuntimeError("cannot change a live class's planner; start a fresh process")
        return
    original_plan, original_warmup = cls._plan, cls.warmup_launches

    def ep_plan(self, *, tokens, topk, activation, apply_router_weight_on_input=False):
        if not self.moe_config.moe_parallel_config.use_ep or strategy == "native":
            return original_plan(self, tokens=tokens, topk=topk, activation=activation,
                                 apply_router_weight_on_input=apply_router_weight_on_input)
        from vllm.model_executor.layers.fused_moe import b12x as integration
        import torch
        own_global = int(getattr(self, "_task3_global_e", global_experts))
        key = (max(1, int(tokens)), int(topk), activation,
               bool(apply_router_weight_on_input), own_global, strategy)
        cache = self.__dict__.setdefault("_task4_reentry_det_m128_plans", {})
        if key in cache:
            return cache[key]
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("EP ownership plan must be warmed before CUDA capture")
        prepared = self._prepared()
        limit, alpha, beta = self._swiglu_params(activation)
        fused_moe = integration._require_b12x_fused_moe()
        base_caps = fused_moe.Caps(
            max_tokens=key[0], num_topk=key[1], device=prepared.w1_fp4.device,
            weight_plan=prepared.plan, core_token_counts=(key[0],),
            route_num_experts=0, quant_mode=self._quant_mode,
            deterministic_output=True,
            apply_router_weight_on_input=key[3], swiglu_limit=limit,
            swiglu_alpha=alpha, swiglu_beta=beta, frozen=True,
        )
        caps, decision = make_caps(base_caps, global_experts=own_global, strategy=strategy)
        plan = fused_moe.plan(caps)
        cache[key] = plan
        self.__dict__.setdefault("_task3_owner_decisions", {})[key] = decision.to_dict()
        return plan

    def ep_warmup(self, layer, *, token_counts):
        if not self.moe_config.moe_parallel_config.use_ep or strategy == "native":
            return original_warmup(self, layer, token_counts=token_counts)
        # Native warmup deduplicates by *native* signatures.  That can omit an
        # ownership-specific M16/M32/M64 regime.  Warm every requested shape
        # separately rather than allowing its first compile during capture.
        return sum(original_warmup(self, layer, token_counts=(count,))
                   for count in sorted({int(x) for x in token_counts if int(x) > 0}))

    cls._plan, cls.warmup_launches = ep_plan, ep_warmup
    cls._task3_owner_planner_install = signature


__all__ = ["STRATEGIES", "OwnershipDecision", "choose_config", "make_caps", "install_on_expert_class"]
