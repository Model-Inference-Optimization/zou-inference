"""Admit short AgentX requests whose asynchronous KV load has completed."""

from itertools import islice
from types import FunctionType

from task4_agentx_shared_prefill_6144 import (
    CadenceObservedScheduler,
    _SharedPrefill6144Core,
    with_prefill_budget,
)
from task4_agentx_shared_prefill_admission import (
    account,
    make_shared_prefill_admission_schedule,
)


def ready_kv_candidate(scheduler):
    base = account.base
    native = base.native
    if (scheduler.connector is None or not scheduler.kv_holding_waiting
            or not scheduler.cache_aware_window
            or scheduler.policy != native.SchedulingPolicy.FCFS
            or scheduler._pause_state != native.PauseState.UNPAUSED
            or scheduler.ec_connector is not None or scheduler.aux_output_connector is not None
            or scheduler.lora_config is not None or scheduler.need_mamba_block_aligned_split
            or scheduler.is_mm_encoder_only):
        return None

    now = account.time.time()
    for request in islice(scheduler.kv_holding_waiting, scheduler.cache_aware_window):
        if now - request.arrival_time >= base.MAX_WAIT_SECONDS:
            break
        if request.request_id in scheduler.failed_recving_kv_req_ids:
            continue
        if request.status == native.RequestStatus.WAITING_FOR_REMOTE_KVS:
            if request.request_id not in scheduler.finished_recving_kv_req_ids:
                continue
            computed = request.num_computed_tokens
            if not scheduler._load_restores_replay_window(request):
                computed -= min(scheduler.prefix_replay_tokens, computed)
            computed = min(computed, request.num_tokens - 1)
        elif (request.status == native.RequestStatus.WAITING
              and (request in scheduler._parked_reservations or request in scheduler._inflight_prefills)):
            # Native promotion already applied any SWA replay rewind.
            computed = request.num_computed_tokens
        else:
            continue

        if (request.num_preemptions or request.num_stale_output_tokens
                or request.resumable or request.has_encoder_inputs or request.use_structured_output):
            continue
        if computed > 0 and 0 < request.num_tokens - computed <= base.MAX_SHORT_TOKENS:
            return request
    return None


def make_ready_kv_schedule():
    replace = account.base.replace_once

    def compile_ready_kv(source, filename, mode):
        source = replace(
            source,
            "    def schedule_waiting(reserved_request=None, early_admission=False):\n",
            "    def schedule_waiting(reserved_request=None, early_admission=False, reserved_ready_kv=False):\n",
        )
        source = replace(
            source,
            "                    request_queue = self.waiting\n"
            "                elif not loads_only:\n",
            "                    request_queue = self.kv_holding_waiting if reserved_ready_kv else self.waiting\n"
            "                elif not loads_only:\n",
        )
        source = replace(
            source,
            "                        reservation_outcome = \"slots\" if num_running >= self.max_num_active_reqs else \"tokens\"\n",
            "                        reservation_outcome = \"slots\" if num_running >= self.max_num_active_reqs else \"tokens\"\n"
            "                        if reserved_ready_kv:\n"
            "                            self._cadence_counts['ready_kv_' + reservation_outcome] += 1\n",
        )
        source = replace(
            source,
            "                        reservation_outcome = 'tokens'\n"
            "                    break\n",
            "                        reservation_outcome = 'tokens'\n"
            "                        if reserved_ready_kv:\n"
            "                            self._cadence_counts['ready_kv_tokens'] += 1\n"
            "                    break\n",
        )
        source = replace(
            source,
            "                    ordinary_prefill = ordinary_prefill_remaining is not None and reserved_request is None and (\n",
            "                    if reserved_ready_kv:\n"
            "                        if not num_computed_tokens or not 0 < num_new_tokens <= MAX_SHORT_TOKENS:\n"
            "                            self._cadence_counts['ready_kv_residual'] += 1\n"
            "                            break\n"
            "                        request_token_budget = min(\n"
            "                            request_token_budget, ordinary_prefill_remaining, MAX_SHORT_TOKENS\n"
            "                        )\n"
            "                        if long_prefill_token_threshold:\n"
            "                            request_token_budget = min(request_token_budget, long_prefill_token_threshold)\n"
            "                        if num_new_tokens > request_token_budget:\n"
            "                            self._cadence_counts['ready_kv_tokens'] += 1\n"
            "                            break\n"
            "                    ordinary_prefill = ordinary_prefill_remaining is not None and (\n"
            "                        reserved_request is None or reserved_ready_kv\n"
            "                    ) and (\n",
        )
        source = replace(
            source,
            "                                    reservation_outcome = 'tokens'\n"
            "                                break\n",
            "                                    reservation_outcome = 'tokens'\n"
            "                                    if reserved_ready_kv:\n"
            "                                        self._cadence_counts['ready_kv_tokens'] += 1\n"
            "                                break\n",
        )
        source = replace(
            source,
            "                        reservation_outcome = 'kv_allocation'\n"
            "                    if early_admission:\n",
            "                        reservation_outcome = 'kv_allocation'\n"
            "                        if reserved_ready_kv:\n"
            "                            self._cadence_counts['ready_kv_kv_allocation'] += 1\n"
            "                    if early_admission:\n",
        )
        source = replace(
            source,
            "                    self.short_prefill_counts[\"admitted_tokens\"] += num_new_tokens\n",
            "                    if reserved_ready_kv:\n"
            "                        self._cadence_counts['ready_kv_admitted'] += 1\n"
            "                        self._cadence_counts['ready_kv_admitted_tokens'] += num_new_tokens\n"
            "                    else:\n"
            "                        self.short_prefill_counts[\"admitted_tokens\"] += num_new_tokens\n",
        )
        source = replace(
            source,
            "        if (ordinary_prefill_remaining is not None and not defer_prefills\n",
            "        if (ordinary_prefill_remaining is not None and not preempted_reqs\n"
            "                and short_request is None and self.kv_holding_waiting\n"
            "                and any(r.is_prefill_chunk for r in self.running)):\n"
            "            ready_request = ready_kv_candidate(self)\n"
            "            if ready_request is not None:\n"
            "                self._cadence_counts['ready_kv_attempts'] += 1\n"
            "                schedule_waiting(ready_request, reserved_ready_kv=True)\n"
            "        if (ordinary_prefill_remaining is not None and not defer_prefills\n",
        )
        return compile(source, filename, mode)

    parent = make_shared_prefill_admission_schedule
    builder = FunctionType(parent.__code__, dict(parent.__globals__, compile=compile_ready_kv))
    return with_prefill_budget(builder(), ready_kv_candidate=ready_kv_candidate)


_schedule_ready_kv = make_ready_kv_schedule()


class _ReadyKVPrefillCore(_SharedPrefill6144Core):
    schedule = with_prefill_budget(_SharedPrefill6144Core.schedule, _schedule_mixed=_schedule_ready_kv)


class ReadyKVPrefillScheduler(CadenceObservedScheduler, _ReadyKVPrefillCore):
    """Admit one ready KV short tail before competing long prefills."""
