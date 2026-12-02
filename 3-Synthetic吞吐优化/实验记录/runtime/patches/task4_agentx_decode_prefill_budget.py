"""Limit ordinary AgentX prefill on steps that actually schedule local decode."""

from bisect import bisect_left
from types import FunctionType

from task4_agentx_aggregate_prefill import (
    CadenceObservedScheduler,
    MAX_ORDINARY_PREFILL_TOKENS,
    account,
    make_aggregate_schedule,
)


def make_decode_competition_schedule():
    replace = account.base.replace_once

    def compile_mixed(source, filename, mode):
        source = replace(
            source,
            "    ordinary_prefill_remaining = MAX_ORDINARY_PREFILL_TOKENS\n",
            "    ordinary_prefill_remaining = None\n",
        )
        source = replace(
            source,
            '        schedule_running("decode")\n',
            '        schedule_running("decode")\n'
            '        if num_scheduled_tokens:\n'
            '            ordinary_prefill_remaining = MAX_ORDINARY_PREFILL_TOKENS\n',
        )
        # Both running-side sites are inside the parent quota additions.
        running_cap = "            if request.is_prefill_chunk:\n                num_new_tokens = min"
        running_charge = "            if request.is_prefill_chunk:\n                ordinary_prefill_remaining -="
        for marker in (running_cap, running_charge):
            source = replace(
                source, marker, marker.replace(
                    "if request.is_prefill_chunk:",
                    "if ordinary_prefill_remaining is not None and request.is_prefill_chunk:",
                ),
            )
        source = replace(
            source,
            "                    ordinary_prefill = reserved_request is None and (\n",
            "                    ordinary_prefill = ordinary_prefill_remaining is not None and reserved_request is None and (\n",
        )
        source = replace(
            source,
            "        MAX_ORDINARY_PREFILL_TOKENS - ordinary_prefill_remaining,\n",
            "        None if ordinary_prefill_remaining is None\n"
            "        else MAX_ORDINARY_PREFILL_TOKENS - ordinary_prefill_remaining,\n",
        )
        return compile(source, filename, mode)

    builder = FunctionType(
        make_aggregate_schedule.__code__,
        dict(make_aggregate_schedule.__globals__, compile=compile_mixed),
    )
    return builder()


_schedule_mixed = make_decode_competition_schedule()


class _DecodePrefillBudgetCore(account.AccountedShortPrefillScheduler):
    def schedule(self, throttle_prefills=False):
        running, waiting = self.get_request_counts()
        if running + waiting <= 1 or not (
            waiting or any(request.is_prefill_chunk for request in self.running)
        ):
            return super().schedule(throttle_prefills)

        request = account.base.short_candidate(self)
        output, outcome, ordinary_prefill = _schedule_mixed(self, throttle_prefills, request)
        if ordinary_prefill is not None:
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


class DecodePrefillBudgetScheduler(CadenceObservedScheduler, _DecodePrefillBudgetCore):
    """Preserve the full ordinary prefill budget until local decode is scheduled."""
