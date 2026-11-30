"""Exercise shared AgentX prefill admission, cadence, and async KV limits."""

from contextlib import redirect_stdout
import io
import json
from types import SimpleNamespace
from unittest.mock import patch

import verify_agentx_aggregate_prefill_cpu as fixture
from verify_task4_agentx_decode_prefill_cadence_guard_cpu import native_accounted
from task4_agentx_shared_prefill_admission import (
    SharedPrefillAdmissionScheduler,
    _SharedPrefillAdmissionCore,
    _schedule_admission,
)


def run(case, throttle=False):
    harness, short = fixture.cadence.make_harness("admitted", False)
    if case == "kv_failure":
        harness.kv_cache_manager.fail_on.add("cold")
    elif case == "waiting_short_tail":
        cold = harness.requests["cold"]
        cold.num_tokens = cold.num_prompt_tokens = 1024
    elif case == "no_decode":
        fixture.remove_request(harness, "decode", "running")
    elif case == "slots":
        harness.max_num_active_reqs = len(harness.running) + 1
    elif case == "short_kv_failure":
        harness.kv_cache_manager.fail_on.add("short")
    elif case == "already_running":
        fixture.remove_request(harness, "cold", "waiting")
        fixture.add_request(harness, fixture.Req("long2", 8192, 122880), running=True)
    elif case in {"extra_waiter", "async_load_limit", "async_load_deferred_step"}:
        fixture.add_request(
            harness, fixture.Req("later_cold", 0, 131072, fixture.Status.WAITING)
        )

    if case in {"async_load_limit", "async_load_deferred_step"}:
        harness.block_size = 256
        harness.scheduler_config.max_async_kv_loads_per_step = 1
        harness.connector_prefix_cache_stats = None
        harness.defer_async_loads = False
        harness._admits_inflight_kv_load = lambda: True
        harness._inflight_prefill_reserved_blocks = lambda: 0
        harness._spec_decode_step_blocks = 0
        harness._load_restores_replay_window = lambda request: False
        harness._reserve_parked = lambda request: None
        harness._holds_kv_blocks = lambda request: request.num_computed_tokens > 0
        harness._build_kv_connector_meta = lambda connector, output: None

        def lookup(request, computed):
            return (32768, True) if request.request_id in {"cold", "later_cold"} else (0, False)

        harness.connector = SimpleNamespace(
            get_num_new_matched_tokens=lookup,
            get_loaded_kv_cache_group_ids=lambda request: (),
            may_load_async=lambda request: request.request_id in {"cold", "later_cold"},
            update_state_after_alloc=lambda *args: None,
        )

    scheduler = SharedPrefillAdmissionScheduler(harness)
    with patch.object(fixture.admission.base, "short_candidate", return_value=short):
        output = scheduler.schedule(throttle)
    tokens = output.num_scheduled_tokens
    assert sum(tokens.values()) == output.total_num_scheduled_tokens
    assert output.total_num_scheduled_tokens <= scheduler.max_num_scheduled_tokens
    assert sum(amount + 4 for amount in tokens.values()) <= scheduler.scheduler_config.max_num_batched_tokens
    assert all(scheduler.requests[rid].num_in_flight_tokens == amount for rid, amount in tokens.items())
    return scheduler, tokens


def main():
    cases = {
        "waiting_cold": (
            False, {"decode": 5, "short": 1280, "cold": 2048, "long": 2048}, 1, 0, False,
        ),
        "waiting_short_tail": (
            False, {"decode": 5, "short": 1280, "cold": 1024, "long": 3072}, 1, 0, False,
        ),
        "kv_failure": (
            False, {"decode": 5, "short": 1280, "long": 4096}, 0, 1, True,
        ),
        "short_kv_failure": (
            False, {"decode": 5, "long": 4096}, 0, 0, True,
        ),
        "slots": (
            False, {"decode": 5, "short": 1280, "long": 4096}, 0, 0, True,
        ),
        "no_decode": (
            False, {"short": 1280, "long": 6904}, 0, 0, True,
        ),
        "cadence_deferral": (True, {"decode": 5}, 0, 0, False),
        "already_running": (
            False, {"decode": 5, "short": 1280, "long2": 2048, "long": 2048}, 0, 0, False,
        ),
        "extra_waiter": (
            False, {"decode": 5, "short": 1280, "cold": 2048, "long": 2048}, 1, 0, False,
        ),
        "async_load_limit": (
            False, {"decode": 5, "short": 1280, "long": 4096}, 0, 0, True,
        ),
        "async_load_deferred_step": (True, {"decode": 5}, 0, 0, False),
    }
    report = {}
    cpu_schedule = fixture.admission.cpu_schedule(_schedule_admission)
    cpu_schedule.__globals__["KVConnectorBlockState"] = SimpleNamespace
    cpu_schedule.__globals__["KV_FETCH_IN_PROGRESS"] = "in_progress"
    with (
        patch.object(fixture.accounted, "__init__", fixture.copy_fixture),
        patch.object(fixture.accounted, "schedule", native_accounted),
        patch.object(fixture.Blocks, "get_block_ids", lambda *_args, **_kwargs: [[]]),
        patch.dict(_SharedPrefillAdmissionCore.schedule.__globals__, {
            "_schedule_mixed": cpu_schedule,
        }),
        redirect_stdout(io.StringIO()),
    ):
        for case, (throttle, expected, admitted, kv_failures, capacity) in cases.items():
            scheduler, tokens = run(case, throttle)
            assert tokens == expected, (case, tokens)
            assert scheduler.prefill_capacity_bound == capacity, (
                case, scheduler.prefill_capacity_bound
            )
            counts = scheduler._cadence_counts
            assert counts["waiting_prefill_admitted_steps"] == admitted, case
            assert counts["waiting_prefill_kv_failure_steps"] == kv_failures, case
            assert counts["waiting_prefill_admitted_tokens"] == (
                tokens["cold"] if admitted else 0
            ), case
            if case == "kv_failure":
                assert scheduler.waiting.peek_request().request_id == "cold"
                assert scheduler.requests["cold"].num_computed_tokens == 0
            elif case == "short_kv_failure":
                assert counts["waiting_prefill_kv_failure_steps"] == 0
                assert counts["waiting_prefill_admitted_steps"] == 0
                assert counts["aggregate_prefill_tokens"] == 4096
                assert len([
                    call for call in scheduler.kv_cache_manager.calls if call[0] == "short"
                ]) == 1
            if case in {"async_load_limit", "async_load_deferred_step"}:
                async_allocations = [
                    (request_id, amount)
                    for request_id, amount, kwargs in scheduler.kv_cache_manager.calls
                    if kwargs.get("delay_cache_blocks")
                ]
            if case == "async_load_limit":
                assert counts["waiting_prefill_async_deferred_steps"] == 1
                assert async_allocations == [("cold", 0)], async_allocations
                assert scheduler.kv_holding_waiting.peek_request().request_id == "cold"
                assert scheduler.waiting.peek_request().request_id == "later_cold"
            elif case == "async_load_deferred_step":
                assert counts["waiting_prefill_async_deferred_steps"] == 0
                assert counts["waiting_prefill_admitted_steps"] == 0
                assert async_allocations == [("cold", 0)], async_allocations
            report[case] = {
                "tokens": tokens,
                "prefill_capacity_bound": capacity,
                "admissions": admitted,
                "kv_failures": kv_failures,
            }
    print(json.dumps({"passed": True, "CPU_only": True, "cases": report}, indent=2))


if __name__ == "__main__":
    main()
