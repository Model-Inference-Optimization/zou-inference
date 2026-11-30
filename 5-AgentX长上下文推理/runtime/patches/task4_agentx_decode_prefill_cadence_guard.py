"""Gate the AgentX rank-local prefill budget on actual decode work."""

from types import FunctionType

from task4_agentx_decode_prefill_budget import (
    CadenceObservedScheduler,
    _DecodePrefillBudgetCore,
    account,
    make_decode_competition_schedule,
)

MAX_ORDINARY_PREFILL_TOKENS = 4096


def make_guarded_decode_competition_schedule():
    replace = account.base.replace_once

    def compile_guarded(source, filename, mode):
        source = replace(
            source,
            "        nonlocal reservation_outcome, ordinary_prefill_remaining\n",
            "        nonlocal reservation_outcome, ordinary_prefill_remaining\n"
            "        quota_blocked_admission = False\n",
        )
        source = replace(
            source,
            "                        if not ordinary_prefill_remaining:\n"
            "                            break\n",
            "                        if not ordinary_prefill_remaining:\n"
            "                            quota_blocked_admission = True\n"
            "                            break\n",
        )
        source = replace(
            source,
            "            self.prefill_capacity_bound = num_waiting > len(self.deferred_waiting)\n",
            "            self.prefill_capacity_bound = num_waiting > len(self.deferred_waiting)\n"
            "            if (quota_blocked_admission and self.prefill_capacity_bound\n"
            "                    and reservation_outcome != 'kv_allocation'):\n"
            "                self._cadence_counts['aggregate_quota_guard_steps'] += 1\n"
            "                self.prefill_capacity_bound = False\n",
        )
        return compile(source, filename, mode)

    builder = FunctionType(
        make_decode_competition_schedule.__code__,
        dict(make_decode_competition_schedule.__globals__, compile=compile_guarded),
    )
    schedule = builder()
    schedule.__globals__["MAX_ORDINARY_PREFILL_TOKENS"] = MAX_ORDINARY_PREFILL_TOKENS
    return schedule


_schedule_guarded = make_guarded_decode_competition_schedule()


class _GuardedDecodePrefillCore(_DecodePrefillBudgetCore):
    schedule = FunctionType(
        _DecodePrefillBudgetCore.schedule.__code__,
        dict(
            _DecodePrefillBudgetCore.schedule.__globals__,
            _schedule_mixed=_schedule_guarded,
            MAX_ORDINARY_PREFILL_TOKENS=MAX_ORDINARY_PREFILL_TOKENS,
        ),
        argdefs=_DecodePrefillBudgetCore.schedule.__defaults__,
        closure=_DecodePrefillBudgetCore.schedule.__closure__,
    )


class GuardedDecodePrefillScheduler(CadenceObservedScheduler, _GuardedDecodePrefillCore):
    """Keep aligned prefill steps and preserve cadence when only the quota is full."""
