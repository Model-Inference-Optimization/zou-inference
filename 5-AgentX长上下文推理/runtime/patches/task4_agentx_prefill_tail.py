"""AgentX-only completion priority within the shared ordinary prefill quota."""

from itertools import islice
from types import FunctionType

from task4_agentx_shared_prefill_6144 import (
    CadenceObservedScheduler,
    _SharedPrefill6144Core,
    with_prefill_budget,
)
from task4_agentx_shared_prefill_admission import account, make_shared_prefill_admission_schedule

TAIL_MAX_TOKENS = 4096
LONG_PROGRESS_TOKENS = 2048


def choose_tail(scheduler, scheduled, limit):
    """Return at most one running or locally cacheable waiting tail."""
    base = account.base
    native = base.native
    if (limit <= 0 or scheduler.policy != native.SchedulingPolicy.FCFS
            or scheduler._pause_state != native.PauseState.UNPAUSED
            or scheduler.ec_connector is not None or scheduler.aux_output_connector is not None
            or scheduler.lora_config is not None or scheduler.need_mamba_block_aligned_split
            or scheduler.is_mm_encoder_only):
        return None, None

    now = account.time.time()
    running_tail = None
    for request in scheduler.running:
        if not request.is_prefill_chunk or request.request_id in scheduled:
            continue
        if now - request.arrival_time >= base.MAX_WAIT_SECONDS:
            return None, None
        remaining = request.num_tokens_with_spec + request.num_output_placeholders - request.num_computed_tokens
        if (running_tail is None and 0 < remaining <= limit
                and scheduler.current_step >= request.next_decode_eligible_step
                and not request.has_encoder_inputs and not request.resumable
                and request.num_tokens + scheduler.num_sampled_tokens_per_step <= scheduler.max_model_len):
            running_tail = request

    if scheduler.kv_holding_waiting or scheduler.async_kv_waiting:
        return None, None
    if scheduler.waiting and now - scheduler.waiting.peek_request().arrival_time >= base.MAX_WAIT_SECONDS:
        return None, None
    if running_tail is not None:
        return running_tail, None
    if (limit <= base.MAX_SHORT_TOKENS or not scheduler.cache_aware_window
            or len(scheduler.running) + scheduler.num_waiting_for_streaming_input >= scheduler.max_num_active_reqs
            or (scheduler.connector is not None
                and scheduler.connector.supports_divergent_local_hybrid_hits)):
        return None, None

    for request in islice(scheduler.waiting, scheduler.cache_aware_window):
        if (request.status != native.RequestStatus.WAITING or request.num_computed_tokens
                or request.num_preemptions or request.num_stale_output_tokens
                or request.resumable or request.has_encoder_inputs or request.use_structured_output
                or now - request.arrival_time >= base.MAX_WAIT_SECONDS):
            break
        if scheduler.connector is not None and scheduler.connector.may_load_async(request):
            continue
        hit = min(scheduler.kv_cache_manager.get_num_cached_tokens(request), request.get_max_cache_hit_length())
        remaining = request.num_tokens - max(0, hit - scheduler.prefix_replay_tokens)
        if base.MAX_SHORT_TOKENS < remaining <= limit:
            return None, request
    return None, None


def make_tail_schedule():
    replace = account.base.replace_once

    def compile_tail(source, filename, mode):
        source = replace(
            source,
            "    def schedule_running(phase):\n",
            "    def schedule_running(phase, tail_request=None):\n",
        )
        source = replace(
            source,
            "        req_index = 0\n"
            "        while req_index < len(self.running) and token_budget > 0:\n"
            "            request = self.running[req_index]\n",
            "        req_index = self.running.index(tail_request) if tail_request is not None else 0\n"
            "        while req_index < len(self.running) and token_budget > 0:\n"
            "            request = self.running[req_index]\n"
            "            if tail_request is not None and request is not tail_request:\n"
            "                break\n",
        )
        source = replace(
            source,
            "                    # The request cannot be scheduled.\n"
            "                    # Preempt the lowest-priority request.\n",
            "                    if tail_request is not None:\n"
            "                        self._cadence_counts['running_tail_kv_failure_steps'] += 1\n"
            "                        break\n"
            "                    # The request cannot be scheduled.\n"
            "                    # Preempt the lowest-priority request.\n",
        )
        source = replace(
            source,
            "    def schedule_waiting(reserved_request=None, early_admission=False):\n",
            "    def schedule_waiting(reserved_request=None, early_admission=False, tail_request=None):\n"
            "        selected_request = reserved_request if tail_request is None else tail_request\n",
        )
        # A failed selected attempt leaves the waiting queue untouched.
        start = source.index("    def schedule_waiting(")
        end = source.index("    if defer_prefills:\n        reservation_outcome", start)
        waiting = source[start:end]
        waiting = replace(
            waiting,
            "            if reserved_request is None and self.cache_aware_window and not defer_prefills:\n",
            "            if selected_request is None and self.cache_aware_window and not defer_prefills:\n",
        )
        waiting = replace(
            waiting,
            "                if reserved_request is not None:\n"
            "                    if loads_only:\n"
            "                        reservation_outcome = \"slots\" if num_running >= self.max_num_active_reqs else \"tokens\"\n"
            "                        break\n"
            "                    request_queue = self.waiting\n",
            "                if selected_request is not None:\n"
            "                    if loads_only:\n"
            "                        if reserved_request is not None:\n"
            "                            reservation_outcome = \"slots\" if num_running >= self.max_num_active_reqs else \"tokens\"\n"
            "                        break\n"
            "                    request_queue = self.waiting\n",
        )
        waiting = replace(
            waiting,
            "                request = reserved_request if reserved_request is not None else request_queue.peek_request()\n",
            "                request = selected_request if selected_request is not None else request_queue.peek_request()\n",
        )
        waiting = waiting.replace(
            "if reserved_request is not None:\n" + 24 * " " + "break\n" + 20 * " " + "skip_request",
            "if selected_request is not None:\n" + 24 * " " + "break\n" + 20 * " " + "skip_request",
        ).replace(
            "if reserved_request is not None:\n" + 32 * " " + "break\n" + 28 * " " + "skip_request",
            "if selected_request is not None:\n" + 32 * " " + "break\n" + 28 * " " + "skip_request",
        ).replace(
            "if reserved_request is not None:\n" + 28 * " " + "break\n" + 24 * " " + "skip_request",
            "if selected_request is not None:\n" + 28 * " " + "break\n" + 24 * " " + "skip_request",
        )
        waiting = replace(
            waiting,
            "                    # Include encoder inputs needed to replay the prefix tail.\n",
            "                    if tail_request is not None:\n"
            "                        actual = request.num_tokens - num_computed_tokens\n"
            "                        if not window_loaded:\n"
            "                            actual += min(self.prefix_replay_tokens, num_computed_tokens)\n"
            "                        if load_kv_async or not MAX_SHORT_TOKENS < actual <= tail_limit:\n"
            "                            self._cadence_counts['waiting_tail_recheck_failed_steps'] += 1\n"
            "                            break\n\n"
            "                    # Include encoder inputs needed to replay the prefix tail.\n",
        )
        waiting = replace(
            waiting,
            "                if reserved_request is None:\n"
            "                    request = request_queue.pop_request()\n"
            "                else:\n"
            "                    request_queue.remove_request(request)\n"
            "                    reservation_outcome = 'admitted'\n"
            "                    self.short_prefill_counts[\"admitted_tokens\"] += num_new_tokens\n",
            "                if selected_request is None:\n"
            "                    request = request_queue.pop_request()\n"
            "                else:\n"
            "                    request_queue.remove_request(request)\n"
            "                    if reserved_request is not None:\n"
            "                        reservation_outcome = 'admitted'\n"
            "                        self.short_prefill_counts[\"admitted_tokens\"] += num_new_tokens\n",
        )
        waiting = replace(
            waiting,
            "                if early_admission and ordinary_prefill:\n"
            "                    self._cadence_counts['waiting_prefill_admitted_steps'] += 1\n",
            "                if (early_admission or tail_request is not None) and ordinary_prefill:\n"
            "                    self._cadence_counts['waiting_prefill_admitted_steps'] += 1\n",
        )
        waiting = replace(
            waiting,
            "                if reserved_request is not None or early_admission:\n",
            "                if selected_request is not None or early_admission:\n",
        )
        waiting = replace(
            waiting,
            "            if reserved_request is None and not defer_prefills and not early_admission:\n",
            "            if selected_request is None and not defer_prefills and not early_admission:\n",
        )
        waiting = replace(
            waiting,
            "                if new_blocks is None:\n"
            "                    if reserved_request is not None:\n",
            "                if new_blocks is None:\n"
            "                    if tail_request is not None:\n"
            "                        self._cadence_counts['waiting_tail_kv_failure_steps'] += 1\n"
            "                    if reserved_request is not None:\n",
        )
        source = source[:start] + waiting + source[end:]
        source = replace(
            source,
            "        if (ordinary_prefill_remaining is not None and not defer_prefills\n",
            "        tail_completed = False\n"
            "        if ordinary_prefill_remaining is not None and not preempted_reqs:\n"
            "            tail_limit = min(\n"
            "                TAIL_MAX_TOKENS,\n"
            "                ordinary_prefill_remaining - LONG_PROGRESS_TOKENS,\n"
            "                token_budget - LONG_PROGRESS_TOKENS,\n"
            "                input_budget - 2 * draft_slots - LONG_PROGRESS_TOKENS,\n"
            "                long_prefill_token_threshold or TAIL_MAX_TOKENS,\n"
            "            )\n"
            "            running_tail, waiting_tail = choose_tail(self, num_scheduled_tokens, tail_limit)\n"
            "            if running_tail is not None:\n"
            "                schedule_running('tail', running_tail)\n"
            "                tail_completed = running_tail.request_id in num_scheduled_tokens\n"
            "                self._cadence_counts['running_tail_completed_steps'] += tail_completed\n"
            "            elif (waiting_tail is not None and (short_request is None\n"
            "                    or short_request.status != RequestStatus.WAITING)):\n"
            "                schedule_waiting(tail_request=waiting_tail)\n"
            "                tail_completed = waiting_tail.request_id in num_scheduled_tokens\n"
            "                self._cadence_counts['waiting_tail_completed_steps'] += tail_completed\n"
            "        if (ordinary_prefill_remaining is not None and not defer_prefills and not tail_completed\n",
        )
        return compile(source, filename, mode)

    parent = make_shared_prefill_admission_schedule
    builder = FunctionType(parent.__code__, dict(parent.__globals__, compile=compile_tail))
    return with_prefill_budget(
        builder(),
        choose_tail=choose_tail,
        TAIL_MAX_TOKENS=TAIL_MAX_TOKENS,
        LONG_PROGRESS_TOKENS=LONG_PROGRESS_TOKENS,
    )


_schedule_tail = make_tail_schedule()


class _PrefillTailCore(_SharedPrefill6144Core):
    schedule = with_prefill_budget(_SharedPrefill6144Core.schedule, _schedule_mixed=_schedule_tail)


class PrefillTailScheduler(CadenceObservedScheduler, _PrefillTailCore):
    """Complete one small prefill tail per mixed step within the existing budgets."""
