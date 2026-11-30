"""Exercise aggregate quota and unchanged native cadence through the CPU scheduler."""

import io
import json
from collections import Counter
from contextlib import redirect_stdout
from unittest.mock import patch

import verify_task4_agentx_cadence_cpu as cadence
from task4_agentx_aggregate_prefill import AggregatePrefillScheduler, _schedule_aggregate


admission = cadence.admission
pinned = admission.cpu_schedule(_schedule_aggregate)
accounted = cadence.parent
Req, Status, Blocks = admission.Req, admission.Status, admission.Blocks


def copy_fixture(scheduler, harness):
    cadence.copy_fixture(scheduler, harness)
    scheduler._admission_wait = {"reserved": Counter(), "ordinary": Counter()}
    scheduler._last_log_time = -float("inf")
    scheduler._last_logged_attempt = 0
    scheduler._publish_work = lambda: None


def add_request(harness, request, running=False):
    harness.requests[request.request_id] = request
    request.num_output_tokens = 0
    if running:
        harness.running.insert(0, request)
    else:
        harness.waiting.add_request(request)


def remove_request(harness, request_id, queue):
    request = harness.requests.pop(request_id)
    if queue == "running":
        harness.running.remove(request)
    else:
        harness.waiting.remove_request(request)


def run_case(case, throttle=False):
    h, short = cadence.make_harness("admitted", False)
    if case in {"running_and_waiting", "failed_waiting", "fresh_single_token"}:
        h.requests["long"].num_computed_tokens = 130048
    elif case == "only_decode":
        remove_request(h, "long", "running")
        remove_request(h, "short", "waiting")
        remove_request(h, "cold", "waiting")
    elif case == "cold_only":
        remove_request(h, "long", "running")
        remove_request(h, "short", "waiting")
        remove_request(h, "decode", "running")
    elif case in {"split", "no_running_decode", "prefill_cadence", "capacity_bound"}:
        add_request(h, Req("long2", 8192, 122880), running=True)
        if case == "split":
            h.requests["long2"].num_computed_tokens = 130048
        if case == "no_running_decode":
            remove_request(h, "decode", "running")
        if case == "capacity_bound":
            h.prefill_capacity_bound = True
    elif case == "no_short_candidate":
        add_request(h, Req("long2", 8192, 122880), running=True)
        remove_request(h, "short", "waiting")
    elif case == "preempt":
        h.kv_cache_manager.fail_on.add("decode")
        long = h.requests["long"]
        h._request_blocks_can_be_freed = lambda request: request is long

        def preempt(request, *args, **kwargs):
            request.status = Status.PREEMPTED
            h.waiting.prepend_requests([request])
            h.reset_preempted_req_ids.add(request.request_id)
            h.kv_cache_manager.fail_on.remove("decode")

        h._preempt_request = preempt
    if case == "failed_waiting":
        h.kv_cache_manager.fail_on.add("cold")
    elif case == "failed_reserve":
        h.kv_cache_manager.fail_on.add("short")
    elif case == "failed_running":
        # Reserved short request has already been staged when allocation fails.
        h.kv_cache_manager.fail_on.add("long")
        h._request_blocks_can_be_freed = lambda *_: True
    elif case == "fresh_single_token":
        h.requests["cold"].num_tokens = h.requests["cold"].num_prompt_tokens = 1
    elif case == "one_cached_token":
        h.requests["cold"].num_tokens = h.requests["cold"].num_prompt_tokens = 4096
        h._get_local_prefix_cache_hit = lambda req, *_: (Blocks(), 4095, 0, False)
        h.waiting.remove_request(short)
        h.requests.pop("short")
    elif case == "swa_replay":
        h.prefix_replay_tokens = 256

    eligible = short if short.request_id in h.requests and case != "no_short_candidate" else None
    with patch.object(admission.account.base, "short_candidate", return_value=eligible):
        scheduler = AggregatePrefillScheduler(h)
        with redirect_stdout(io.StringIO()) as stream:
            output = scheduler.schedule(throttle)
    assert scheduler._cadence_counts["steps"] == 1
    assert output.num_scheduled_tokens == {
        rid: scheduler.requests[rid].num_in_flight_tokens for rid in output.num_scheduled_tokens
    }
    assert output.total_num_scheduled_tokens == sum(output.num_scheduled_tokens.values())
    assert output.total_num_scheduled_tokens <= h.max_num_scheduled_tokens
    assert sum(n + 4 for n in output.num_scheduled_tokens.values()) <= h.scheduler_config.max_num_batched_tokens
    records = [json.loads(line.split(" ", 1)[1]) for line in stream.getvalue().splitlines()]
    assert records[-1]["counts"] == scheduler._cadence_counts
    return scheduler, output


def native_cpu_schedule(h, throttle=False):
    return cadence.native_schedule(h, throttle)


def main():
    cases = {
        "split": (False, {"decode": 5, "short": 1280, "long2": 1024, "long": 1024}, 2048, "admitted"),
        "running_and_waiting": (False, {"decode": 5, "short": 1280, "long": 1024, "cold": 1024}, 2048, "admitted"),
        "failed_waiting": (False, {"decode": 5, "short": 1280, "long": 1024}, 1024, "admitted"),
        "failed_reserve": (False, {"decode": 5, "long": 2048}, 2048, "kv_allocation"),
        "failed_running": (False, {"decode": 5, "short": 1280, "cold": 2048}, 2048, "admitted"),
        "prefill_cadence": (True, {"decode": 5}, 0, "prefill_cadence"),
        "capacity_bound": (True, {"decode": 5, "short": 1280, "long2": 2048}, 2048, "admitted"),
        "no_running_decode": (True, {"short": 1280, "long2": 2048}, 2048, "admitted"),
        "only_decode": (False, {"decode": 5}, None, None),
        "cold_only": (True, {"cold": 8188}, None, None),
        "no_short_candidate": (False, {"decode": 5, "long2": 2048}, 2048, None),
        "preempt": (False, {"decode": 5}, 0, "decode_preemption"),
        "fresh_single_token": (False, {"decode": 5, "short": 1280, "long": 1024, "cold": 1}, 1025, "admitted"),
        "one_cached_token": (False, {"decode": 5, "long": 2048, "cold": 1}, 2048, None),
        "swa_replay": (False, {"decode": 5, "short": 1536, "long": 2048}, 2048, "admitted"),
    }
    results = {}
    with (
        patch.object(accounted, "__init__", copy_fixture),
        patch.object(accounted, "schedule", native_cpu_schedule),
        patch("task4_agentx_aggregate_prefill._schedule_aggregate", pinned),
        patch.object(Blocks, "get_block_ids", lambda *_args, **_kwargs: [[]]),
    ):
        for case, (throttle, expected, charge, outcome) in cases.items():
            h, output = run_case(case, throttle)
            assert output.num_scheduled_tokens == expected, (case, output.num_scheduled_tokens)
            assert h._cadence_counts.get("aggregate_prefill_tokens") == charge, case
            assert h.short_prefill_counts["attempt_steps"] == (outcome is not None), case
            if outcome is not None:
                assert h.short_prefill_counts["outcome_" + outcome] == 1, case
                if outcome == "admitted":
                    assert sum(h._admission_wait["reserved"].values()) == 1
            if case == "failed_waiting":
                assert h.waiting.peek_request().request_id == "cold"
                assert h.waiting.peek_request().num_computed_tokens == 0
            elif case == "preempt":
                assert output.preempted_req_ids == {"long"}
                assert not h.kv_cache_manager.hits
            elif case == "failed_running":
                assert not output.preempted_req_ids
            elif case == "swa_replay":
                assert h.kv_cache_manager.calls[1][:2] == ("short", 1280)
                assert h.kv_cache_manager.hits == [("short", 129792)]
            if "decode" in expected:
                assert output.scheduled_spec_decode_tokens["decode"] == [0, 1, 2, 3], case
            results[case] = {"tokens": output.num_scheduled_tokens, "ordinary_prefill": charge}
    print(json.dumps({"passed": True, "CPU_only": True, "cases": results}))


if __name__ == "__main__":
    main()
