"""Compare admission-accounting output with the serving parent on CPU."""

import io
import json
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import FunctionType, MethodType
from unittest.mock import patch

from task4_short_prefill import scheduler as base
from task4_short_prefill_accounting import scheduler as account


ROOT = Path.cwd()
FIXTURE = ROOT / "runtime/patches/composition_prefill_20261114/verify_cpu.py"
namespace = {"__file__": str(FIXTURE), "__name__": "short_prefill_cpu_fixture"}
fixture = FIXTURE.read_text().split("\ncount=0;examples=[]", 1)[0]
fixture = fixture.replace(
    'source.verify_sources()',
    'source.V = Path(base.native.__file__).resolve().parents[3]\nsource.verify_sources()',
)
namespace["base"] = base
exec(compile(fixture, str(FIXTURE), "exec"), namespace)
Harness, Req, Status, Queue, Blocks = (
    namespace[key] for key in ("Harness", "Req", "Status", "Queue", "Blocks")
)
Queue.remove_request = lambda self, request: self.items.remove(request)


def cpu_schedule(schedule):
    return FunctionType(schedule.__code__, dict(
        schedule.__globals__, **namespace["ns"], MAX_SHORT_TOKENS=base.MAX_SHORT_TOKENS,
    ))


PARENT = cpu_schedule(base._schedule_short)
ACCOUNTED = cpu_schedule(account._schedule_accounted)


def make_harness(case):
    prefill = Req("long", 4096, 126976)
    decode = Req("decode", 131100, 5)
    short = Req("short", 0, 1280, Status.WAITING)
    cold = Req("cold", 0, 131072, Status.WAITING)
    short.arrival_time = account.time.time() - 0.02
    h = Harness([decode, prefill], [cold, short])
    h.vllm_config.speculative_config.max_num_new_slots_for_drafting = 4
    h.num_lookahead_tokens = h.num_spec_tokens = 4
    h._drafts_unused = lambda *args: False
    h._get_local_prefix_cache_hit = lambda req, *_: (
        Blocks(), 129792 if req is short else 0, 0, False
    )
    if case == "tokens":
        h.scheduler_config.max_num_batched_tokens = 100
    elif case == "no_input_budget":
        h.scheduler_config.max_num_batched_tokens = 13
    elif case == "no_token_budget":
        h.max_num_scheduled_tokens = 5
    elif case == "spec_padding_budget":
        h.scheduler_config.max_num_batched_tokens = 16
        h._get_local_prefix_cache_hit = lambda req, *_: (
            Blocks(), 131071 if req is short else 0, 0, False
        )
    elif case == "slots":
        h.num_waiting_for_streaming_input = 30
    elif case == "kv_allocation":
        h.kv_cache_manager.fail_on.add("short")
    elif case == "cache_or_async":
        h._get_local_prefix_cache_hit = lambda *_: (Blocks(), 0, 0, False)
    elif case == "ordinary":
        h.scheduler_config.max_num_batched_tokens = 100
        h.running.remove(prefill)
        h.waiting.remove_request(cold)
    elif case == "other":
        h._handle_blocked_waiting_request = lambda req: req is not short
    elif case == "decode_preemption":
        h.kv_cache_manager.fail_on.add("decode")
        h._request_blocks_can_be_freed = lambda request: request is prefill

        def preempt(request, *args, **kwargs):
            request.status = Status.PREEMPTED
            h.waiting.prepend_requests([request])
            h.reset_preempted_req_ids.add(request.request_id)

        h._preempt_request = preempt
    return h, short


def signature(harness, output):
    return (
        output.num_scheduled_tokens,
        output.total_num_scheduled_tokens,
        [item.request_id for item in output.scheduled_new_reqs],
        output.scheduled_spec_decode_tokens,
        output.preempted_req_ids,
        output.num_spec_tokens_to_schedule,
        output.skip_drafts,
        [req.request_id for req in harness.running],
        [req.request_id for req in harness.waiting],
        {
            rid: (req.status, req.num_computed_tokens, req.num_in_flight_tokens)
            for rid, req in harness.requests.items()
        },
        harness.kv_cache_manager.hits,
        [(rid, tokens) for rid, tokens, _ in harness.kv_cache_manager.calls],
    )


def main():
    expected = {
        "admitted": "admitted",
        "tokens": "tokens",
        "no_input_budget": "tokens",
        "no_token_budget": "tokens",
        "spec_padding_budget": "tokens",
        "slots": "slots",
        "kv_allocation": "kv_allocation",
        "cache_or_async": "cache_or_async",
        "other": "other",
        "ordinary": "tokens",
        "prefill_cadence": "prefill_cadence",
        "decode_preemption": "decode_preemption",
    }
    for case, wanted in expected.items():
        parent, parent_short = make_harness(case)
        candidate, candidate_short = make_harness(case)
        parent.short_prefill_counts = Counter()
        candidate.short_prefill_counts = Counter()
        throttle = case == "prefill_cadence"
        prior = PARENT(parent, throttle, parent_short)
        output, outcome = ACCOUNTED(candidate, throttle, candidate_short)
        assert outcome == wanted, (case, outcome, wanted)
        assert signature(parent, prior) == signature(candidate, output), case
        if case == "admitted":
            assert output.num_scheduled_tokens == {
                "short": 1280, "decode": 5, "long": 6895,
            }
        elif case == "ordinary":
            assert output.num_scheduled_tokens["short"] == 87

    for case, kind in (("admitted", "reserved"), ("ordinary", "ordinary"), ("tokens", None)):
        h, short = make_harness(case)
        h.short_prefill_counts = Counter()
        h._rank = 0
        h._admission_wait = {"reserved": Counter(), "ordinary": Counter()}
        h._last_log_time = -float("inf")
        h._last_logged_attempt = 0
        h._publish_work = lambda: None
        h._write_admission_counts = MethodType(
            account.AccountedShortPrefillScheduler._write_admission_counts, h
        )
        with (
            patch.object(base, "short_candidate", return_value=short),
            patch.object(account, "_schedule_accounted", ACCOUNTED),
            redirect_stdout(io.StringIO()) as stream,
        ):
            account.AccountedShortPrefillScheduler.schedule(h)
        payload = json.loads(stream.getvalue().split(" ", 1)[1])
        assert sum(n for label, n in payload["counts"].items() if label.startswith("outcome_")) == 1
        for histogram in ("reserved", "ordinary"):
            assert sum(payload["wait_ms_by_bucket_upper_bound"][histogram].values()) == (histogram == kind)
    print(json.dumps({"passed": True, "matched_schedule_cases": expected, "tested_log_records": 3}))


if __name__ == "__main__":
    main()
