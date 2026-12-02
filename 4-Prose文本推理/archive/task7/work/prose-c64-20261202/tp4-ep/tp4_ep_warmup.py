"""TP4/DP1 B12X EP pre-capture warmup for task7's vLLM 0.34 adapter.

Importing this module uses only the standard library. Call ``install`` after
installing the EP adapter and its B12X import shim, before model construction.
The module changes no installed source, weights, routes, or serving settings.
"""
from __future__ import annotations

import functools
import importlib
import inspect
from collections.abc import Iterable
from typing import Any


def warmup_counts(token_counts: Iterable[int], dp_size: int = 1) -> tuple[int, ...]:
    """Capture uses one replicated token shape on every TP rank; no input gather."""
    if type(dp_size) is not int or dp_size != 1:
        raise ValueError("This warmup is scoped to TP4/DP1 EP4 with replicated expert inputs")
    counts: set[int] = set()
    for count in token_counts:
        if type(count) is not int:
            raise TypeError("Warmup token counts must be integers")
        if count > 0:
            counts.add(count)
    return tuple(sorted(counts))


def _manager_token_counts(manager: Any) -> set[int]:
    """Read actual target/draft graph descriptors; no inferred K multiplier."""
    if manager is None:
        return set()
    descriptors = getattr(manager, "_capture_descs", None)
    if not isinstance(descriptors, dict):
        raise RuntimeError("Unsupported vLLM CUDA graph manager descriptor API")
    return {
        int(desc.num_tokens)
        for group in descriptors.values()
        for desc in group
        if int(desc.num_tokens) > 0
    }


def worker_local_token_counts(worker: Any, capture_sizes: Iterable[int]) -> tuple[int, ...]:
    """Union serving capacity and actual target/DSpark graph token shapes."""
    config = worker.vllm_config
    parallel = config.parallel_config
    if not (
        parallel.enable_expert_parallel
        and parallel.data_parallel_size == 1
        and parallel.tensor_parallel_size == 4
        and parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
    ):
        raise ValueError("TP4 EP warmup requires TP4/DP1/PP1/PCP1 with EP enabled")
    if parallel.enable_eplb or parallel.enable_dbo:
        raise ValueError("Base TP4 EP warmup does not qualify EPLB or DBO")
    counts = {int(n) for n in capture_sizes if int(n) > 0}
    scheduler = worker.scheduler_config
    counts.add(int(scheduler.max_num_batched_tokens))
    if scheduler.max_num_scheduled_tokens is not None:
        counts.add(int(scheduler.max_num_scheduled_tokens))
    counts.update(
        size for size in (config.compilation_config.compile_sizes or ())
        if type(size) is int and size > 0
    )
    runner = worker.model_runner
    counts.update(_manager_token_counts(runner.cudagraph_manager))
    speculator = getattr(runner, "speculator", None)
    if speculator is not None:
        # DSpark inherits DFlash and owns query_cudagraph_manager. Fail closed
        # for other draft graph layouts rather than assuming K or K+1.
        if not hasattr(speculator, "query_cudagraph_manager"):
            raise RuntimeError("Only DSpark/DFlash query graph managers are qualified")
        counts.update(_manager_token_counts(speculator.query_cudagraph_manager))
    if not counts or min(counts) <= 0:
        raise ValueError("Warmup shapes must be positive")
    return tuple(sorted(counts))


def _require_parameters(function: Any, parameters: set[str], name: str) -> None:
    if not parameters.issubset(inspect.signature(function).parameters):
        raise RuntimeError(f"Unsupported {name} signature")


def install(experts_cls: type | None = None) -> type:
    """Install only the source-qualified TP4 EP warmup, after base EP v2 install.

    The explicit call is the opt-in. The adapter's existing opt-in controls
    remain responsible for whether model construction may select EP kernels.
    """
    torch = importlib.import_module("torch")
    vb = importlib.import_module("vllm.model_executor.layers.fused_moe.b12x")
    warmup_module = importlib.import_module("vllm.model_executor.warmup.b12x_warmup")
    kernel_module = importlib.import_module("vllm.model_executor.warmup.kernel_warmup")
    cls = experts_cls or vb.B12xExperts
    if getattr(cls, "_task7_tp4_ep_warmup", False):
        return cls
    if not getattr(cls, "_task7_tp4_ep_research_v2", False):
        raise RuntimeError("Install the scoped B12X EP v2 adapter first")
    _require_parameters(cls._plan, {"tokens", "topk", "activation",
                                  "apply_router_weight_on_input"}, "B12xExperts._plan")
    _require_parameters(cls.warmup_launches, {"layer", "token_counts"},
                        "B12xExperts.warmup_launches")
    _require_parameters(warmup_module.b12x_warmup, {"worker", "cudagraph_capture_sizes"},
                        "b12x_warmup")
    native_launches = cls.warmup_launches
    native_worker_warmup = warmup_module.b12x_warmup
    if kernel_module.b12x_warmup is not native_worker_warmup:
        raise RuntimeError("B12X warmup alias was replaced by another overlay")

    @functools.wraps(native_launches)
    def ep_launches(self: Any, layer: Any, *, token_counts: Iterable[int]) -> int:
        parallel = self.moe_config.moe_parallel_config
        if not parallel.use_ep:
            return native_launches(self, layer, token_counts=token_counts)
        if not (parallel.dp_size == 1 and parallel.ep_size == 4
                and not parallel.use_all2all_kernels
                and parallel.tp_size == parallel.pcp_size == parallel.sp_size == 1
                and parallel.all2all_backend == "allgather_reducescatter"
                and not parallel.enable_eplb):
            raise ValueError("Unexpected B12X TP4 EP warmup topology")
        if vb._is_current_stream_capturing():
            raise RuntimeError("TP4 EP warmup must finish before CUDA capture")
        if self._quant_mode != "w4a8_mx" or layer.apply_router_weight_on_input:
            raise ValueError("TP4 EP warmup qualifies MXFP4 W4A8 output-weighted routing only")
        prepared = self._prepared()
        mapping = layer.expert_map
        if (mapping is None or mapping.data_ptr() != self._task3_map_ptr
                or int(prepared.num_experts) != self._task3_local_e):
            raise ValueError("TP4 EP warmup must use the loaded expert partition")
        counts = warmup_counts(token_counts, parallel.dp_size)
        topk = int(self.moe_config.experts_per_token)
        activation = layer.activation
        with torch.inference_mode():
            for tokens in counts:
                # No regime dedup: exact M keys are frozen and cached by each
                # representative provider; eager graph forwards fill remaining
                # layer instances before their capture (see rationale).
                plan = self._plan(tokens=tokens, topk=topk, activation=activation,
                                  apply_router_weight_on_input=False)
                if plan.launch_plan.deterministic_output:
                    raise ValueError("TP4 EP warmup requires native zero-initialized atomic output")
                hidden = torch.zeros((tokens, int(prepared.hidden_size)),
                                     dtype=self.moe_config.in_dtype,
                                     device=prepared.w1_fp4.device)
                output = torch.empty_like(hidden)
                ids = torch.arange(topk, device=hidden.device, dtype=torch.int32)
                ids = ids.remainder(int(prepared.num_experts))
                ids = ids.unsqueeze(0).expand(tokens, -1).contiguous()
                weights = torch.full((tokens, topk), 1.0 / topk,
                                     dtype=torch.float32, device=hidden.device)
                scratch = torch.empty((vb._b12x_scratch_nbytes(plan),),
                                      dtype=torch.uint8, device=hidden.device)
                vb._run_b12x_moe_plan(
                    plan=plan, scratch=scratch, hidden_states=hidden,
                    prepared=prepared, topk_weights=weights, topk_ids=ids,
                    output=output, unit_scale_contract=False,
                )
                # Release activations before allocating the next shape.
                del hidden, output, ids, weights, scratch
        return len(counts)

    @functools.wraps(native_worker_warmup)
    def ep_worker_warmup(worker: Any, cudagraph_capture_sizes: list[int]) -> None:
        parallel = worker.vllm_config.parallel_config
        if not parallel.enable_expert_parallel:
            return native_worker_warmup(worker, cudagraph_capture_sizes)
        local_counts = worker_local_token_counts(worker, cudagraph_capture_sizes)
        dtype = getattr(worker.model_config, "dtype", torch.bfloat16)
        if dtype not in (torch.bfloat16, torch.float16):
            dtype = torch.bfloat16
        # Native helper only scans target modules. Scan the draft too, deduping
        # shared provider objects/signatures across both models exactly once.
        models = [worker.get_model()]
        draft = worker.get_draft_model()
        if draft is not None:
            models.append(draft)
        units: dict[Any, Any] = {}
        for model in models:
            for unit in warmup_module._collect_warmup_units(model, local_counts, dtype):
                units.setdefault(unit.key, unit)
        if not any(unit.name == "MoE" for unit in units.values()):
            raise RuntimeError("TP4 EP warmup found no loaded B12X expert provider")
        warmup_module._compile_warmup_units(units.values())
        logger = importlib.import_module("vllm.logger").init_logger(__name__)
        logger.info("Task7 B12X TP4 EP warmup: replicated shapes=%s; expert shapes=%s; "
                    "provider signatures=%d", local_counts,
                    warmup_counts(local_counts), len(units))

    cls.warmup_launches = ep_launches
    cls._task7_tp4_ep_warmup = True
    warmup_module.b12x_warmup = ep_worker_warmup
    kernel_module.b12x_warmup = ep_worker_warmup
    return cls
