"""Validate the 6144-token shared prefill policy against the pinned scheduler."""

from contextlib import redirect_stdout
from io import StringIO
import json
from unittest.mock import patch

import verify_agentx_aggregate_prefill_cpu as fixture
from task4_agentx_shared_prefill_6144 import (
    SharedPrefill6144Scheduler,
    _SharedPrefill6144Core,
    _schedule_6144,
)
from verify_task4_agentx_decode_prefill_cadence_guard_cpu import native_accounted


def check(case, expected, quota, admitted):
    harness, short = fixture.cadence.make_harness("admitted", False)
    harness.scheduler_config.long_prefill_token_threshold = 4096
    if case == "two_running":
        fixture.remove_request(harness, "cold", "waiting")
        fixture.add_request(harness, fixture.Req("long2", 8192, 122880), running=True)
    elif case == "one_running":
        fixture.remove_request(harness, "cold", "waiting")
    elif case == "pure_prefill":
        fixture.remove_request(harness, "decode", "running")
    scheduler = SharedPrefill6144Scheduler(harness)
    with patch.object(fixture.admission.base, "short_candidate", return_value=short):
        output = scheduler.schedule(case == "deferred")
    assert output.num_scheduled_tokens == expected, (case, output.num_scheduled_tokens)
    assert sum(expected.values()) == output.total_num_scheduled_tokens
    assert sum(tokens + 4 for tokens in expected.values()) <= harness.scheduler_config.max_num_batched_tokens
    counters = scheduler._cadence_counts
    assert counters["aggregate_prefill_tokens"] == quota, (case, counters)
    assert counters["aggregate_saturated_steps"] == int(quota == 6144), (case, counters)
    assert counters["waiting_prefill_admitted_tokens"] == admitted, (case, counters)
    return expected


def main():
    cases = {
        "waiting_cold": ({"decode": 5, "short": 1280, "cold": 2048, "long": 4096}, 6144, 2048),
        "two_running": ({"decode": 5, "short": 1280, "long2": 3072, "long": 3072}, 6144, 0),
        "one_running": ({"decode": 5, "short": 1280, "long": 4096}, 4096, 0),
        "pure_prefill": ({"short": 1280, "long": 4096, "cold": 2804}, 0, 0),
        "deferred": ({"decode": 5}, 0, 0),
    }
    with (
        patch.object(fixture.accounted, "__init__", fixture.copy_fixture),
        patch.object(fixture.accounted, "schedule", native_accounted),
        patch.object(fixture.Blocks, "get_block_ids", lambda *_args, **_kwargs: [[]]),
        patch.dict(_SharedPrefill6144Core.schedule.__globals__, {
            "_schedule_mixed": fixture.admission.cpu_schedule(_schedule_6144),
        }),
        redirect_stdout(StringIO()),
    ):
        results = {name: check(name, *args) for name, args in cases.items()}
    print(json.dumps({"passed": True, "cases": results}, indent=2))


if __name__ == "__main__":
    main()
