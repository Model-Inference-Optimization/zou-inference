"""Give AgentX shared prefill up to 6144 tokens on steps with local decode."""

from types import FunctionType

from task4_agentx_shared_prefill_admission import (
    CadenceObservedScheduler,
    _SharedPrefillAdmissionCore,
    _schedule_admission,
)


MAX_ORDINARY_PREFILL_TOKENS = 6144


def with_prefill_budget(schedule, **overrides):
    return FunctionType(
        schedule.__code__,
        dict(schedule.__globals__, MAX_ORDINARY_PREFILL_TOKENS=MAX_ORDINARY_PREFILL_TOKENS,
             **overrides),
        argdefs=schedule.__defaults__,
        closure=schedule.__closure__,
    )


_schedule_6144 = with_prefill_budget(_schedule_admission)


class _SharedPrefill6144Core(_SharedPrefillAdmissionCore):
    schedule = with_prefill_budget(_SharedPrefillAdmissionCore.schedule, _schedule_mixed=_schedule_6144)


class SharedPrefill6144Scheduler(CadenceObservedScheduler, _SharedPrefill6144Core):
    """Run the shared admission scheduler with a 6144-token ordinary quota."""
