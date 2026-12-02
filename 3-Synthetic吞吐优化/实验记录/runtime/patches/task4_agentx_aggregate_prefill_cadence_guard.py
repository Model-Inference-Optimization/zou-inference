"""Keep rank-local prefill quota exhaustion from disabling cadence."""

from types import FunctionType

from task4_agentx_aggregate_prefill import (
    CadenceObservedScheduler,
    _AggregatePrefillCore,
    account,
    make_aggregate_schedule,
)


def make_guarded_schedule():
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
            "            if quota_blocked_admission and self.prefill_capacity_bound:\n"
            "                self._cadence_counts['aggregate_quota_guard_steps'] += 1\n"
            "                self.prefill_capacity_bound = False\n",
        )
        return compile(source, filename, mode)

    builder = FunctionType(
        make_aggregate_schedule.__code__,
        dict(make_aggregate_schedule.__globals__, compile=compile_guarded),
    )
    return builder()


_schedule_guarded = make_guarded_schedule()


class _CadenceGuardedPrefillCore(_AggregatePrefillCore):
    schedule = FunctionType(
        _AggregatePrefillCore.schedule.__code__,
        dict(_AggregatePrefillCore.schedule.__globals__, _schedule_aggregate=_schedule_guarded),
        argdefs=_AggregatePrefillCore.schedule.__defaults__,
        closure=_AggregatePrefillCore.schedule.__closure__,
    )


class CadenceGuardedPrefillScheduler(CadenceObservedScheduler, _CadenceGuardedPrefillCore):
    """Report the cadence used by the aggregate scheduler."""
