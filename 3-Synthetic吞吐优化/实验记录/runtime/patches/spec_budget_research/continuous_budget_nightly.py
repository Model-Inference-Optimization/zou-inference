"""Explicit task3 nightly live DSpark budget/cost overlay.

Install after device initialization and before model load via the worker extension.
No installed vLLM file is edited. All runner hooks are instance-local. Native GPU
admission, query compaction and rejection sampling remain untouched. DSpark still
generates K drafts: this candidate only reduces target verification work.
"""
from __future__ import annotations

from dataclasses import asdict
import functools
import hashlib
import inspect
import os
from pathlib import Path
from typing import Any

import numpy as np

from budget_policy import BudgetSettings, ContinuousBudgetPolicy, Route
from online_timing import BatchTimingInfo, OnlineTimingRing

MARKER = "TASK3_DSPARK_ONLINE_VERIFICATION_BUDGET_V1"
EXPECTED_SOURCES = {
    "v1/worker/gpu/spec_decode/adaptive_verification.py": "a865c39ab0191432bc7d43ecb5e3a984081d9f596324dda6424712f6fec6dd36",
    "v1/worker/gpu/model_runner.py": "3d5b41570da45f995ab8f748bf5b650e1dc8599f7a453547d5bb8a0c3f26f004",
    "v1/worker/gpu/async_utils.py": "25362999f233ae5eeb3388b78c28b728c4d6d6737561eff61c948131bb2f82e9",
    "v1/worker/gpu/cudagraph_utils.py": "ff3e61e2a309cf900bd7b07e736614f64715b5de2608b2b558513e7916b3f548",
    "v1/worker/gpu/input_batch.py": "ada7b6827bcd5a1df8d7ba855d9d423a073745f3fbde4673417ad203016a4d54",
    "v1/worker/gpu/spec_decode/dspark/speculator.py": "3cae81503c36fa99dff7b8aeb76bb022216125a3bddd83d9e5e9809529c666d3",
    "v1/worker/gpu/spec_decode/dflash/speculator.py": "8d817253e260320de95e0bb2a91dcc0083d31c510bfb0161e20a92c06e35d062",
    "v1/worker/gpu/spec_decode/acceptance_estimator.py": "4174dcd08975487221fbf5a2f7660824529e6acb95c64e375e67bb6a3d84a66f",
}


def settings_from_env() -> BudgetSettings:
    def value(name: str) -> str | None:
        text = os.environ.get(name, "").strip()
        return text or None
    return BudgetSettings(
        target_depth=value("TASK3_SPEC_TARGET_DEPTH"),
        depth_cap=value("TASK3_SPEC_DEPTH_CAP"),
        sample_every=int(value("TASK3_SPEC_SAMPLE_EVERY") or 8),
        pending_limit=int(value("TASK3_SPEC_EVENT_RING") or 8),
        ema_alpha=float(value("TASK3_SPEC_COST_ALPHA") or 0.2),
        point_prior=float(value("TASK3_SPEC_POINT_PRIOR") or 4),
        log_every=int(value("TASK3_SPEC_LOG_EVERY") or 128),
    )


def verify_sources(root: Path) -> dict[str, str]:
    actual = {}
    for relative, expected in EXPECTED_SOURCES.items():
        digest = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError(f"Task3 spec budget source changed: {relative}")
        actual[relative] = digest
    return actual


def select_native_budget(manager: Any, policy: ContinuousBudgetPolicy,
                         num_tokens_per_req: dict[str, int],
                         draft_tokens: dict[str, list[int]],
                         route_builder, broadcast_budget) -> int:
    """Use real native state, then publish exactly its compaction contract.

The input mappings and GPU confidence buffers are never changed. This replaces
only the host get_num_tokens policy; native compact_batch/reallocate_drafts and
the native rejection sampler still consume its result.
"""
    if manager.cost_tables is None:
        raise RuntimeError("Native adaptive cost profiling has not completed")
    req_ids = list(num_tokens_per_req)
    n = len(req_ids)
    scheduled = np.fromiter(num_tokens_per_req.values(), dtype=np.int32, count=n)
    capacities = np.fromiter((len(draft_tokens.get(r, ())) for r in req_ids),
                             dtype=np.int32, count=n)
    non_draft = scheduled - capacities
    if np.any(non_draft < manager.num_bonus_tokens):
        raise RuntimeError("Native scheduler supplied fewer query rows than bonus logits")
    slots = np.fromiter(map(manager.req_states.req_id_to_index.__getitem__, req_ids),
                        dtype=np.int32, count=n)
    computed = manager.req_states.num_computed_tokens_np[slots]
    prefill_len = manager.req_states.prefill_len.np[slots]
    sampling_requests = int(np.count_nonzero(computed + non_draft >= prefill_len))
    # Mirrors gather_batch_req_state: single new token over cached context may
    # use a decode graph even when formally completing a prefill.
    computed_prefill = manager.req_states.num_computed_prefill_tokens[slots]
    is_prefilling = computed_prefill < prefill_len
    one_token_ext = (non_draft == 1) & (computed_prefill > 0)
    decode_eligible = bool((~is_prefilling | one_token_ext).all())
    mean_context = float(np.mean(computed + scheduled)) if n else 0.0
    max_budget = min(int(capacities.sum()),
                     max(0, manager._max_total_logits - n * manager.num_bonus_tokens))
    decision = policy.select(
        capacities=capacities,
        confidence=manager._stale_confidences[manager._stale_idx].np[slots],
        non_draft_tokens=int(non_draft.sum()), sampling_requests=sampling_requests,
        max_budget=max_budget, tables=manager.cost_tables,
        route_for_tokens=route_builder(n, int(scheduled.max()), decode_eligible),
        mean_context=mean_context, mixed_prefill=bool(is_prefilling.any()),
    )
    budget = int(broadcast_budget(decision.budget))
    if not 0 <= budget <= max_budget:
        raise RuntimeError("Broadcast adaptive budget exceeds native capacity")
    manager._batch_budget = (
        {r: int(k) for r, k in zip(req_ids, capacities, strict=True)},
        {r: int(k) for r, k in zip(req_ids, non_draft, strict=True)},
        budget,
    )
    return int(non_draft.sum()) + budget


class _TimingProxy:
    """Delegate native initialization profiling, adding only live sparse events."""
    def __init__(self, native, state):
        self.native, self.state = native, state

    def collect(self):
        return self.native.collect()

    def record_batch(self, input_batch, full_cudagraph):
        self.native.record_batch(input_batch, full_cudagraph)
        if self.state.live and self.state.manager is not None:
            route = self.state.actual_route
            if route is None:
                raise RuntimeError("Missing actual DP-synchronized graph descriptor")
            contexts = input_batch.seq_lens_cpu_upper_bound[:input_batch.num_reqs]
            if contexts.device.type != "cpu":
                raise RuntimeError("Budget telemetry must not copy GPU context lengths")
            self.state.batch_info = BatchTimingInfo(
                Route(route.mode, input_batch.num_tokens_after_padding,
                      input_batch.num_reqs_after_padding),
                input_batch.num_tokens, input_batch.num_reqs,
                float(contexts.numpy().mean()), bool(input_batch.has_prefill),
            )

    def forward_start(self):
        self.native.forward_start()
        if self.state.live and self.state.batch_info is not None:
            self.state.ring.target_start(self.state.batch_info)

    def forward_end(self):
        self.native.forward_end()

    def drafter_start(self):
        self.native.drafter_start()

    def drafter_end(self):
        self.native.drafter_end()


class LiveBudgetState:
    def __init__(self, runner, settings, *, event_factory, broadcast_budget,
                 uniform_token_count, logger):
        self.runner = runner
        self.settings = settings
        self.policy = ContinuousBudgetPolicy(settings, runner.num_speculative_steps)
        self.ring = OnlineTimingRing(event_factory, settings.sample_every, settings.pending_limit)
        self.broadcast_budget = broadcast_budget
        self.uniform_token_count = uniform_token_count
        self.logger = logger
        self.manager = None
        self.live = False
        self.runtime_ready = False
        self.batch_info = None
        self.actual_route = None
        self.original_get_num_tokens = None
        self._route_cache = {}
        self.latest_completed_cost_sample = None

    def routes(self, num_reqs, max_query_len, decode_eligible):
        graph_manager = self.runner.cudagraph_manager
        def route(tokens):
            uniform = self.uniform_token_count(
                num_reqs, tokens, max_query_len, decode_graph_eligible=decode_eligible)
            key = num_reqs, tokens, uniform, max_query_len if decode_eligible else None
            result = self._route_cache.get(key)
            if result is None:
                desc = graph_manager.dispatch(
                    num_reqs, tokens, uniform, num_active_loras=0,
                    max_query_len=max_query_len if decode_eligible else None,
                    num_ubatches=1,
                )
                result = Route(desc.cg_mode.name, desc.num_tokens, desc.num_reqs or num_reqs)
                self._route_cache[key] = result
            return result
        return route

    def ensure_manager(self):
        manager = self.runner.adaptive_verification
        if manager is None:
            raise RuntimeError("Task3 budget enabled but native adaptive manager is absent")
        if manager is self.manager:
            return
        if self.manager is not None:
            raise RuntimeError("Replacing a live adaptive manager requires reinstall")
        if manager.cost_tables is None:
            raise RuntimeError("Task3 live budget started before native cost profiling")
        self.manager = manager
        self.original_get_num_tokens = manager.get_num_tokens
        @functools.wraps(self.original_get_num_tokens)
        def get_num_tokens(num_tokens_per_req, draft_tokens):
            result = select_native_budget(manager, self.policy, num_tokens_per_req,
                                          draft_tokens, self.routes, self.broadcast_budget)
            if self.policy.decisions % self.settings.log_every == 0:
                self.logger.info("task3 spec budget: %s", self.snapshot())
            return result
        manager.get_num_tokens = get_num_tokens
        self.logger.info("task3 live verification budget attached; draft K remains %d",
                         self.runner.num_speculative_steps)

    def harvest(self):
        for sample in self.ring.poll():
            if self.manager is not None and self.manager.cost_tables is not None:
                self.policy.costs.observe(sample, self.manager.cost_tables)
                self.latest_completed_cost_sample = sample

    def snapshot(self):
        return {"marker": MARKER, "runtime_ready": self.runtime_ready, "manager_attached": self.manager is not None,
                "policy": self.policy.summary(), "timing": self.ring.summary(),
                "latest_completed_cost_sample": (
                    asdict(self.latest_completed_cost_sample)
                    if self.latest_completed_cost_sample is not None else None),
                "gpu_correctness_validated": False, "performance_validated": False}


def attach_runner(runner, settings, *, event_factory, broadcast_budget,
                  uniform_token_count, logger):
    """Wire live target boundaries, native metadata, and DSpark propose in place."""
    if getattr(runner, "_task3_live_budget_state", None) is not None:
        raise RuntimeError("Task3 live budget is already installed on this runner")
    state = LiveBudgetState(runner, settings, event_factory=event_factory,
                            broadcast_budget=broadcast_budget,
                            uniform_token_count=uniform_token_count, logger=logger)
    native_execute = runner.execute_model
    native_prepare = runner.prepare_inputs
    native_propose = runner.speculator.propose

    @functools.wraps(native_prepare)
    def prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras):
        state.actual_route = Route(batch_desc.cg_mode.name, batch_desc.num_tokens,
                                   batch_desc.num_reqs or len(batch_req_state.req_ids))
        return native_prepare(scheduler_output, batch_req_state, batch_desc, num_active_loras)

    @functools.wraps(native_execute)
    def execute_model(scheduler_output, intermediate_tensors=None, dummy_run=False,
                      skip_attn_for_dummy_run=False, is_profile=False, context_len=0,
                      valid_dummy_state_slots=False, randomize_inputs=False):
        state.live = state.runtime_ready and not dummy_run and not is_profile
        state.batch_info = state.actual_route = None
        if state.ring.active is not None:
            state.ring.cancel()
        if state.live:
            state.ensure_manager()
            state.harvest()
        try:
            result = native_execute(
                scheduler_output, intermediate_tensors=intermediate_tensors,
                dummy_run=dummy_run, skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                is_profile=is_profile, context_len=context_len,
                valid_dummy_state_slots=valid_dummy_state_slots,
                randomize_inputs=randomize_inputs)
            if state.live:
                state.ring.target_end()
            return result
        except BaseException:
            state.ring.cancel()
            raise
        finally:
            state.live = False

    @functools.wraps(native_propose)
    def propose(*args, **kwargs):
        if kwargs.get("dummy_run", False):
            return native_propose(*args, **kwargs)
        # Native skip_drafts keeps context KV current but does not run a draft.
        # Such samples must not overwrite the full K drafter's cost curve.
        if kwargs.get("num_speculative_tokens") == 0:
            state.ring.cancel()
            return native_propose(*args, **kwargs)
        state.ring.draft_start()
        try:
            result = native_propose(*args, **kwargs)
        except BaseException:
            state.ring.cancel()
            raise
        state.ring.draft_end()
        return result

    # No native class, global factory, admission kernel, or sampler is replaced.
    runner.step_timing = _TimingProxy(runner.step_timing, state)
    runner.prepare_inputs = prepare_inputs
    runner.execute_model = execute_model
    runner.speculator.propose = propose
    runner._task3_live_budget_state = state
    return state


def install_worker(worker, settings: BudgetSettings | None = None):
    import torch
    import vllm
    from vllm.distributed import get_tp_group
    from vllm.logger import init_logger
    from vllm.v1.worker.gpu import model_runner as runner_module
    from vllm.v1.worker.gpu.async_utils import StepTimingCollector
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
    import sm120_adaptive_varlen

    runner = worker.model_runner
    if (getattr(worker.device, "type", None) != "cuda"
            or getattr(runner, "model", None) is not None
            or getattr(runner, "model_state", None) is not None
            or getattr(runner, "attn_groups", None)
            or getattr(runner, "cudagraph_manager", None) is not None):
        raise RuntimeError("Install after CUDA initialization, before model/cache/graph load")
    if not isinstance(runner, runner_module.GPUModelRunner):
        raise RuntimeError("Requires the reviewed nightly GPU model runner")
    if not isinstance(runner.speculator, DSparkSpeculator):
        raise RuntimeError("This budget implementation requires native DSpark")
    if not isinstance(runner.step_timing, StepTimingCollector):
        raise RuntimeError("Another timing collector requires explicit composition")
    for method, fields in ((runner.execute_model, ("scheduler_output", "dummy_run")),
                           (runner.prepare_inputs, ("batch_desc", "num_active_loras")),
                           (runner.speculator.propose, ("num_speculative_tokens", "dummy_run"))):
        if not all(field in inspect.signature(method).parameters for field in fields):
            raise RuntimeError("Nightly live budget hook signature changed")
    settings = settings or settings_from_env()
    settings.validate(runner.num_speculative_steps)
    hashes = verify_sources(Path(vllm.__file__).resolve().parent)
    metadata_state = sm120_adaptive_varlen.install(worker.vllm_config)
    state = attach_runner(
        runner, settings, event_factory=lambda: torch.cuda.Event(enable_timing=True),
        broadcast_budget=lambda value: get_tp_group().broadcast_object(value, src=0),
        uniform_token_count=runner_module.get_uniform_decode_token_count,
        logger=init_logger(__name__),
    )
    native_warmup = worker.compile_or_warm_up_model
    @functools.wraps(native_warmup)
    def finish_initialization(*args, **kwargs):
        result = native_warmup(*args, **kwargs)
        manager = runner.adaptive_verification
        if manager is None or manager.cost_tables is None:
            raise RuntimeError("Native adaptive cost profiling did not finish during worker initialization")
        state.runtime_ready = True
        init_logger(__name__).info("task3 live budget armed after worker warmup and cost profiling")
        return result
    worker.compile_or_warm_up_model = finish_initialization
    return {"marker": MARKER, "source_hashes": hashes,
            "settings": asdict(settings), "metadata": metadata_state,
            "live_hooks_installed": True, "native_manager_checked_on_first_live_step": True,
            "draft_tokens_per_request": runner.num_speculative_steps,
            "budget_controls": "target_verification_only",
            "gpu_correctness_validated": False, "performance_validated": False,
            "state": state.snapshot()}


class Task3ContinuousBudgetWorkerExtension:
    def init_worker_extension(self):
        from vllm.logger import init_logger
        result = install_worker(self)
        init_logger(__name__).info("task3 continuous verification budget installed: %s", result)
