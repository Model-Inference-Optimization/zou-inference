"""AgentX aggregate prefill cap over the accounted short-prefill scheduler."""

from bisect import bisect_left
from types import FunctionType

from task4_agentx_cadence_observer import CadenceObservedScheduler
from task4_short_prefill_accounting import scheduler as account


MAX_ORDINARY_PREFILL_TOKENS = 2048


def make_aggregate_schedule():
    base = account.base
    replace = base.replace_once

    def compile_capped(source, filename, mode):
        source = replace(
            source,
            "    reservation_outcome = 'other'\n",
            "    reservation_outcome = 'other'\n"
            "    ordinary_prefill_remaining = MAX_ORDINARY_PREFILL_TOKENS\n",
        )
        source = replace(
            source,
            "    def schedule_running(phase):\n",
            "    def schedule_running(phase):\n"
            "        nonlocal ordinary_prefill_remaining\n",
        )
        source = replace(
            source,
            "            # Make sure the input position does not exceed the max model len.\n",
            "            if request.is_prefill_chunk:\n"
            "                num_new_tokens = min(num_new_tokens, ordinary_prefill_remaining)\n\n"
            "            # Make sure the input position does not exceed the max model len.\n",
        )
        source = replace(
            source,
            "            req_to_new_blocks[request_id] = new_blocks\n"
            "            num_scheduled_tokens[request_id] = num_new_tokens\n",
            "            req_to_new_blocks[request_id] = new_blocks\n"
            "            num_scheduled_tokens[request_id] = num_new_tokens\n"
            "            if request.is_prefill_chunk:\n"
            "                ordinary_prefill_remaining -= num_new_tokens\n",
        )
        source = replace(
            source,
            "        nonlocal reservation_outcome\n",
            "        nonlocal reservation_outcome, ordinary_prefill_remaining\n",
        )
        source = replace(
            source,
            "                num_replay_tokens = 0\n",
            "                num_replay_tokens = 0\n"
            "                ordinary_prefill = False\n",
        )
        source = replace(
            source,
            "                    num_new_tokens = request.num_tokens - num_computed_tokens\n",
            "                    num_new_tokens = request.num_tokens - num_computed_tokens\n"
            "                    ordinary_prefill = reserved_request is None and (\n"
            "                        num_computed_tokens == 0 or num_new_tokens > 1\n"
            "                    )\n"
            "                    if ordinary_prefill:\n"
            "                        if not ordinary_prefill_remaining:\n"
            "                            break\n"
            "                        request_token_budget = min(\n"
            "                            request_token_budget, ordinary_prefill_remaining\n"
            "                        )\n",
        )
        source = replace(
            source,
            "                num_scheduled_tokens[request_id] = num_new_tokens\n"
            "                token_budget -= num_new_tokens\n",
            "                num_scheduled_tokens[request_id] = num_new_tokens\n"
            "                if ordinary_prefill:\n"
            "                    ordinary_prefill_remaining -= num_new_tokens\n"
            "                token_budget -= num_new_tokens\n",
        )
        source = replace(
            source,
            '        else:\n'
            '            schedule_waiting(short_request)\n'
            '        schedule_running("remaining")\n'
            '        if (short_request.request_id in num_scheduled_tokens\n',
            '        elif short_request is not None:\n'
            '            schedule_waiting(short_request)\n'
            '        schedule_running("remaining")\n'
            '        if (short_request is not None\n'
            '                and short_request.request_id in num_scheduled_tokens\n',
        )
        source = replace(
            source,
            "    return scheduler_output, reservation_outcome\n",
            "    return (\n"
            "        scheduler_output, reservation_outcome,\n"
            "        MAX_ORDINARY_PREFILL_TOKENS - ordinary_prefill_remaining,\n"
            "    )\n",
        )
        return compile(source, filename, mode)

    # Feed the extension into the existing accounted transform, preserving its
    # native source hash check and the exact admission/allocation order.
    builder = FunctionType(
        account.make_accounted_schedule.__code__,
        dict(account.make_accounted_schedule.__globals__, compile=compile_capped),
    )
    schedule = builder()
    schedule.__globals__["MAX_ORDINARY_PREFILL_TOKENS"] = MAX_ORDINARY_PREFILL_TOKENS
    return schedule


_schedule_aggregate = make_aggregate_schedule()


class _AggregatePrefillCore(account.AccountedShortPrefillScheduler):
    def schedule(self, throttle_prefills=False):
        running, waiting = self.get_request_counts()
        if running + waiting <= 1 or not (
            waiting or any(request.is_prefill_chunk for request in self.running)
        ):
            return super().schedule(throttle_prefills)

        request = account.base.short_candidate(self)
        output, outcome, ordinary_prefill = _schedule_aggregate(self, throttle_prefills, request)
        self._cadence_counts["aggregate_cap_steps"] += 1
        self._cadence_counts["aggregate_prefill_tokens"] += ordinary_prefill
        if ordinary_prefill == MAX_ORDINARY_PREFILL_TOKENS:
            self._cadence_counts["aggregate_saturated_steps"] += 1

        if request is not None:
            self.short_prefill_counts["attempt_steps"] += 1
            self.short_prefill_counts["outcome_" + outcome] += 1
            if request.request_id in output.num_scheduled_tokens:
                kind = "reserved" if outcome == "admitted" else "ordinary"
                bounds = account.WAIT_BUCKETS_MS
                wait_ms = max(0.0, 1000 * (account.time.time() - request.arrival_time))
                index = bisect_left(bounds, wait_ms)
                upper = bounds[index] if index < len(bounds) else "over_30000"
                self._admission_wait[kind][upper] += 1
            self._write_admission_counts()
        self._publish_work()
        return output


class AggregatePrefillScheduler(CadenceObservedScheduler, _AggregatePrefillCore):
    """Observe native cadence while capping ordinary prefill rows on the rank."""
