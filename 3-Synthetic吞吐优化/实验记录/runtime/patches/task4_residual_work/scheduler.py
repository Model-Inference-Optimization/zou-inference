"""Opt-in residual-work admission and mixed-load token-budget scheduling."""
import itertools
import json
import os
import sys
import time
from collections import Counter
from .scheduler_logic import TelemetryMixin
from .routing import verify_upstream
from .admission_policy import plan_waiting, protected_prefill_cap, is_prefill
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

class ResidualWorkScheduler(TelemetryMixin, AsyncScheduler):
    def __init__(self, *args, **kwargs):
        if os.environ.get("TASK4_RESIDUAL_WORK") != "1":
            raise RuntimeError("Residual scheduler requires explicit opt-in")
        verify_upstream()
        self._residual_counts = Counter()
        self._residual_plan_cache = None
        super().__init__(*args, **kwargs)
        self._residual_enabled = (getattr(self.policy, "value", None) == "fcfs"
            and self.cache_config.enable_prefix_caching)
        self._residual_window = int(os.environ.get(
            "TASK4_RESIDUAL_WINDOW", str(self.max_num_active_reqs)))
        self._residual_max_wait = float(os.environ.get("TASK4_RESIDUAL_MAX_WAIT_S", "30"))
        if self._residual_window < 2 or self._residual_max_wait <= 0:
            raise ValueError("Invalid residual policy settings")
        if self._residual_enabled:
            # Upstream calls our override after allocating RUNNING requests.
            self.cache_aware_window = self._residual_window
        print("[task4-residual] " + json.dumps({"rank":self.parallel_config.data_parallel_rank,
            "enabled":self._residual_enabled,"window":self._residual_window,
            "max_wait_s":self._residual_max_wait,
            "cache_probe":"get_num_cached_tokens/read-only",
            "policy":"residual-prefill+decode-first+short-waiter-budget"}),
            file=sys.stderr, flush=True)

    def _residual_plan(self):
        head = list(itertools.islice(self.waiting, self._residual_window))
        key = tuple(request.request_id for request in head)
        if self._residual_plan_cache is not None and self._residual_plan_cache[0] == key:
            return self._residual_plan_cache[1]
        begin = time.perf_counter_ns()
        reordered,costs,order = plan_waiting(head,
            self.kv_cache_manager.get_num_cached_tokens, time.time(),
            self._residual_max_wait)
        self._residual_counts["probe_ns"] += time.perf_counter_ns() - begin
        self._residual_counts["probed_requests"] += len(costs)
        plan = (head,reordered,costs,order)
        self._residual_plan_cache = (key,plan)
        return plan

    def _reorder_waiting_by_cached_prefix(self):
        if not self._residual_enabled or len(self.waiting) < 2:
            return
        # RUNNING allocations may have evicted free cached blocks since the
        # budget planning phase. Refresh at the actual admission boundary.
        self._residual_plan_cache = None
        head,reordered,costs,order = self._residual_plan()
        if order == list(range(len(head))):
            return
        self.waiting.remove_requests(head)
        for request in reversed(reordered):
            self.waiting.prepend_request(request)
        self._residual_counts["waiting_reorders"] += 1

    def schedule(self, *args, **kwargs):
        if not self._residual_enabled:
            return super().schedule(*args, **kwargs)
        self._residual_plan_cache = None
        # Preserve stable order within each phase. Upstream still owns KV,
        # slot admission, async outputs, drafts, preemption and token positions.
        before = [r.request_id for r in self.running]
        self.running.sort(key=is_prefill)
        if before != [r.request_id for r in self.running]:
            self._residual_counts["decode_first_reorders"] += 1
        cap = 0
        throttle = kwargs.get("throttle_prefills", args[0] if args else False)
        if (self.waiting and len(self.running) < self.max_num_active_reqs and not throttle
                and any(is_prefill(r) for r in self.running)):
            head,reordered,costs,order = self._residual_plan()
            # Reserve only for the actual next selected waiter. An aged long
            # head or a blocked barrier must not borrow a later short one's cost.
            eligible_costs = [costs[order[0]]] if order and order[0] in costs else []
            draft = self.vllm_config.speculative_config
            draft_slots = draft.max_num_new_slots_for_drafting if draft else 0
            cap = protected_prefill_cap(self.running, eligible_costs,
                min(self.max_num_scheduled_tokens,self.scheduler_config.max_num_batched_tokens),
                self.block_size, draft_slots)
        previous = self.scheduler_config.long_prefill_token_threshold
        previous_adaptive = self.adaptive_long_prefill_threshold
        if cap:
            self.scheduler_config.long_prefill_token_threshold = min(previous,cap) if previous else cap
            self.adaptive_long_prefill_threshold = False
            self._residual_counts["protected_short_waiter_steps"] += 1
        try:
            output = super().schedule(*args, **kwargs)
        finally:
            self.scheduler_config.long_prefill_token_threshold = previous
            self.adaptive_long_prefill_threshold = previous_adaptive
        self._residual_counts["steps"] += 1
        if self._residual_counts["steps"] == 1 or self._residual_counts["steps"] % 128 == 0:
            print("[task4-residual] " + json.dumps({"rank":self.parallel_config.data_parallel_rank,
                "counts":dict(self._residual_counts)}), file=sys.stderr,flush=True)
        return output
