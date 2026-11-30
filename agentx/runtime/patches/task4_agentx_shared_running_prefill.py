"""Share the AgentX decode-gated prefill budget across running requests."""

from types import FunctionType

from task4_agentx_decode_prefill_cadence_guard import (
    CadenceObservedScheduler,
    _GuardedDecodePrefillCore,
    account,
    make_guarded_decode_competition_schedule,
)

PREFILL_SHARE_GRANULARITY = 256


def make_shared_running_prefill_schedule():
    replace = account.base.replace_once

    def compile_shared(source, filename, mode):
        source = replace(
            source,
            "    def schedule_running(phase):\n"
            "        nonlocal ordinary_prefill_remaining\n",
            "    def schedule_running(phase):\n"
            "        nonlocal ordinary_prefill_remaining\n"
            "        remaining_prefills = set()\n"
            "        if phase == 'remaining' and ordinary_prefill_remaining is not None:\n"
            "            remaining_prefills = {\n"
            "                request.request_id for request in self.running\n"
            "                if request.is_prefill_chunk\n"
            "                and request.request_id not in num_scheduled_tokens\n"
            "                and self.current_step >= request.next_decode_eligible_step\n"
            "                and request.num_tokens_with_spec + request.num_output_placeholders\n"
            "                    > request.num_computed_tokens\n"
            "            }\n",
        )
        source = replace(
            source,
            "            if ordinary_prefill_remaining is not None and request.is_prefill_chunk:\n"
            "                num_new_tokens = min(num_new_tokens, ordinary_prefill_remaining)\n",
            "            if ordinary_prefill_remaining is not None and request.is_prefill_chunk:\n"
            "                count = len(remaining_prefills)\n"
            "                remaining_prefills.discard(request.request_id)\n"
            "                share = ordinary_prefill_remaining\n"
            "                if count > 1:\n"
            "                    share = max(1, share // count)\n"
            "                    if share >= PREFILL_SHARE_GRANULARITY:\n"
            "                        share -= share % PREFILL_SHARE_GRANULARITY\n"
            "                num_new_tokens = min(num_new_tokens, ordinary_prefill_remaining, share)\n",
        )
        return compile(source, filename, mode)

    builder = FunctionType(
        make_guarded_decode_competition_schedule.__code__,
        dict(make_guarded_decode_competition_schedule.__globals__, compile=compile_shared),
    )
    schedule = builder()
    schedule.__globals__["PREFILL_SHARE_GRANULARITY"] = PREFILL_SHARE_GRANULARITY
    return schedule


_schedule_shared = make_shared_running_prefill_schedule()


class _SharedRunningPrefillCore(_GuardedDecodePrefillCore):
    schedule = FunctionType(
        _GuardedDecodePrefillCore.schedule.__code__,
        dict(_GuardedDecodePrefillCore.schedule.__globals__, _schedule_mixed=_schedule_shared),
        argdefs=_GuardedDecodePrefillCore.schedule.__defaults__,
        closure=_GuardedDecodePrefillCore.schedule.__closure__,
    )


class SharedRunningPrefillScheduler(CadenceObservedScheduler, _SharedRunningPrefillCore):
    """Give each eligible running prefill a share after decode and short admission."""
