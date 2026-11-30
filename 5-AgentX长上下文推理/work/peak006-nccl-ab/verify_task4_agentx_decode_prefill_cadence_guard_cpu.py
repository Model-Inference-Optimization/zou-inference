"""Verify the AgentX decode-gated budget and follow-up prefill cadence."""

from contextlib import redirect_stdout
import io
import json
from unittest.mock import patch

import verify_agentx_aggregate_prefill_cpu as fixture
from task4_agentx_decode_prefill_cadence_guard import (
    GuardedDecodePrefillScheduler,
    _GuardedDecodePrefillCore,
    _schedule_guarded,
)


def native_accounted(scheduler, throttle=False):
    short = fixture.admission.base.short_candidate(scheduler)
    if short is None:
        return fixture.cadence.native_schedule(scheduler, throttle)
    return fixture.cadence.accounted_schedule(scheduler, throttle, short)[0]


def run(case):
    harness, short = fixture.cadence.make_harness("admitted", False)
    if case == "pure_prefill":
        fixture.remove_request(harness, "decode", "running")
    elif case == "decode_delayed":
        harness.requests["decode"].next_decode_eligible_step = harness.current_step + 2
    elif case in {"shared_budget", "kv_failure"}:
        long = harness.requests["long"]
        long.num_computed_tokens = long.num_prompt_tokens - 1024
        if case == "kv_failure":
            harness.kv_cache_manager.fail_on.add("cold")
    elif case == "slots":
        harness.max_num_active_reqs = len(harness.running) + 1
    elif case == "only_decode":
        fixture.remove_request(harness, "long", "running")
        fixture.remove_request(harness, "cold", "waiting")
        fixture.remove_request(harness, "short", "waiting")
        short = None
    elif case == "uncached":
        fixture.remove_request(harness, "short", "waiting")
        short = None
    elif case == "short_kv_failure":
        harness.kv_cache_manager.fail_on.add("short")

    scheduler = GuardedDecodePrefillScheduler(harness)
    with patch.object(fixture.admission.base, "short_candidate", return_value=short):
        output = scheduler.schedule(False)
    tokens = output.num_scheduled_tokens
    assert sum(tokens.values()) == output.total_num_scheduled_tokens
    assert sum(value + 4 for value in tokens.values()) <= harness.scheduler_config.max_num_batched_tokens
    assert all(scheduler.requests[rid].num_in_flight_tokens == value for rid, value in tokens.items())

    next_step = None
    if case == "quota_then_defer":
        decode = scheduler.requests["decode"]
        decode.num_tokens = decode.num_computed_tokens + 1
        decode.spec_token_ids = [0, 1, 2, 3]
        with patch.object(fixture.admission.base, "short_candidate", return_value=None):
            next_step = scheduler.schedule(True).num_scheduled_tokens
    return tokens, next_step, scheduler


def main():
    cases = {
        "pure_prefill": ({"short": 1280, "long": 6904}, 0, True, 0),
        "decode_delayed": ({"short": 1280, "long": 6904}, 0, True, 0),
        "quota_then_defer": ({"decode": 5, "short": 1280, "long": 4096}, 4096, False, 1),
        "shared_budget": ({"decode": 5, "short": 1280, "long": 1024, "cold": 3072}, 4096, False, 0),
        "kv_failure": ({"decode": 5, "short": 1280, "long": 1024}, 1024, True, 0),
        "slots": ({"decode": 5, "short": 1280, "long": 4096}, 4096, True, 0),
        "only_decode": ({"decode": 5}, 0, False, 0),
        "uncached": ({"decode": 5, "long": 4096}, 4096, False, 1),
        "short_kv_failure": ({"decode": 5, "long": 4096}, 4096, True, 0),
    }
    report = {}
    with (
        patch.object(fixture.accounted, "__init__", fixture.copy_fixture),
        patch.object(fixture.accounted, "schedule", native_accounted),
        patch.object(fixture.Blocks, "get_block_ids", lambda *_args, **_kwargs: [[]]),
        patch.dict(_GuardedDecodePrefillCore.schedule.__globals__, {
            "_schedule_mixed": fixture.admission.cpu_schedule(_schedule_guarded),
        }),
        redirect_stdout(io.StringIO()),
    ):
        for case, (expected, ordinary_tokens, capacity_bound, guarded_steps) in cases.items():
            tokens, next_step, scheduler = run(case)
            assert tokens == expected, (case, tokens)
            assert scheduler.prefill_capacity_bound == capacity_bound, (case, scheduler.prefill_capacity_bound)
            counts = scheduler._cadence_counts
            assert counts["aggregate_prefill_tokens"] == ordinary_tokens, case
            assert counts["aggregate_quota_guard_steps"] == guarded_steps, case
            assert counts["aggregate_cap_steps"] == (ordinary_tokens > 0), case
            if case == "quota_then_defer":
                assert next_step == {"decode": 5}, next_step
                assert counts["deferred_decode_steps"] == 1
            elif case == "short_kv_failure":
                assert scheduler.short_prefill_counts["outcome_kv_allocation"] == 1
            report[case] = {
                "tokens": tokens,
                "next_step": next_step,
                "ordinary_prefill_tokens": ordinary_tokens,
                "capacity_bound": capacity_bound,
                "quota_guarded_steps": guarded_steps,
            }
    print(json.dumps({"passed": True, "CPU_only": True, "cases": report}, indent=2))


if __name__ == "__main__":
    main()
