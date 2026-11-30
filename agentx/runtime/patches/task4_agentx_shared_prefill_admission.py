"""Share AgentX prefill work between running and waiting requests."""

from types import FunctionType

from task4_agentx_shared_running_prefill import (
    CadenceObservedScheduler,
    _SharedRunningPrefillCore,
    account,
    make_shared_running_prefill_schedule,
)

WAITING_PREFILL_TOKENS = 2048


def make_shared_prefill_admission_schedule():
    replace = account.base.replace_once

    def compile_shared_admission(source, filename, mode):
        source = replace(
            source,
            "    def schedule_waiting(reserved_request=None):\n"
            "        nonlocal reservation_outcome, ordinary_prefill_remaining\n",
            "    early_admission_kv_failure = False\n\n"
            "    def schedule_waiting(reserved_request=None, early_admission=False):\n"
            "        nonlocal reservation_outcome, ordinary_prefill_remaining\n"
            "        nonlocal early_admission_kv_failure\n",
        )
        source = replace(
            source,
            "                    if (\n"
            "                        (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)\n",
            "                    if early_admission and ordinary_prefill:\n"
            "                        request_token_budget = min(\n"
            "                            request_token_budget, WAITING_PREFILL_TOKENS\n"
            "                        )\n"
            "                        if self.connector is not None and self.connector.may_load_async(request):\n"
            "                            early_admission_kv_failure = True\n"
            "                            self._cadence_counts['waiting_prefill_async_deferred_steps'] += 1\n"
            "                            break\n\n"
            "                    if (\n"
            "                        (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)\n",
        )
        source = replace(
            source,
            "                    if request_queue is not self.async_kv_waiting:\n"
            "                        break\n",
            "                    if request_queue is not self.async_kv_waiting:\n"
            "                        if early_admission:\n"
            "                            early_admission_kv_failure = True\n"
            "                            self._cadence_counts['waiting_prefill_async_deferred_steps'] += 1\n"
            "                        break\n",
        )
        source = replace(
            source,
            "                if new_blocks is None:\n"
            "                    if reserved_request is not None:\n"
            "                        reservation_outcome = 'kv_allocation'\n",
            "                if new_blocks is None:\n"
            "                    if reserved_request is not None:\n"
            "                        reservation_outcome = 'kv_allocation'\n"
            "                    if early_admission:\n"
            "                        early_admission_kv_failure = True\n"
            "                        self._cadence_counts['waiting_prefill_kv_failure_steps'] += 1\n",
        )
        source = replace(
            source,
            "                if reserved_request is not None:\n"
            "                    break\n\n"
            "            # re-queue requests skipped in this pass ahead of older skipped items.\n",
            "                if early_admission and ordinary_prefill:\n"
            "                    self._cadence_counts['waiting_prefill_admitted_steps'] += 1\n"
            "                    self._cadence_counts['waiting_prefill_admitted_tokens'] += num_new_tokens\n"
            "                if reserved_request is not None or early_admission:\n"
            "                    break\n\n"
            "            # re-queue requests skipped in this pass ahead of older skipped items.\n",
        )
        source = replace(
            source,
            "            if reserved_request is None and not defer_prefills:\n",
            "            if reserved_request is None and not defer_prefills and not early_admission:\n",
        )
        source = replace(
            source,
            "                    and reservation_outcome != 'kv_allocation'):\n",
            "                    and not early_admission_kv_failure\n"
            "                    and reservation_outcome != 'kv_allocation'):\n",
        )
        source = replace(
            source,
            '        schedule_running("remaining")\n',
            "        if (ordinary_prefill_remaining is not None and not defer_prefills\n"
            "                and token_budget > 0 and input_budget > draft_slots\n"
            "                and not preempted_reqs and self.waiting\n"
            "                and (short_request is None or short_request.request_id not in self.requests\n"
            "                     or short_request.status != RequestStatus.WAITING)\n"
            "                and not self.kv_holding_waiting and not self.async_kv_waiting\n"
            "                and self._pause_state == PauseState.UNPAUSED\n"
            "                and len(self.running) + self.num_waiting_for_streaming_input\n"
            "                    < self.max_num_active_reqs\n"
            "                and any(r.is_prefill_chunk and r.request_id not in num_scheduled_tokens\n"
            "                        for r in self.running)):\n"
            "            schedule_waiting(early_admission=True)\n"
            '        schedule_running("remaining")\n',
        )
        return compile(source, filename, mode)

    builder = FunctionType(
        make_shared_running_prefill_schedule.__code__,
        dict(make_shared_running_prefill_schedule.__globals__, compile=compile_shared_admission),
    )
    schedule = builder()
    schedule.__globals__["WAITING_PREFILL_TOKENS"] = WAITING_PREFILL_TOKENS
    return schedule


_schedule_admission = make_shared_prefill_admission_schedule()


class _SharedPrefillAdmissionCore(_SharedRunningPrefillCore):
    schedule = FunctionType(
        _SharedRunningPrefillCore.schedule.__code__,
        dict(_SharedRunningPrefillCore.schedule.__globals__, _schedule_mixed=_schedule_admission),
        argdefs=_SharedRunningPrefillCore.schedule.__defaults__,
        closure=_SharedRunningPrefillCore.schedule.__closure__,
    )


class SharedPrefillAdmissionScheduler(CadenceObservedScheduler, _SharedPrefillAdmissionCore):
    """Give waiting prefill one admission opportunity within the shared budget."""
