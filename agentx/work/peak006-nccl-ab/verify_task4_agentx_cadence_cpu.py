"""Exercise the diagnostic observer with the pinned scheduling method on CPU."""

import copy
import importlib.util
import io
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import MethodType
from unittest.mock import patch


root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
import verify_short_prefill_admission_cpu as admission


def load_observer(path):
    spec = importlib.util.spec_from_file_location("task4_agentx_cadence_observer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


observer = load_observer(root / "task4_agentx_cadence_observer.py")
parent = admission.account.AccountedShortPrefillScheduler
fixture = admission.namespace
native = admission.base.native
fixture["ns"].update(
    IterationDetails=native.IterationDetails, CachedRequestData=native.CachedRequestData,
)
node = next(n for n in fixture["cls"].body if n.name == "_make_cached_request_data")
fixture["execute"](copy.deepcopy(node))
decode_details = fixture["ns"]["_make_cached_request_data"]
native_schedule = admission.cpu_schedule(native.Scheduler.schedule)
accounted_schedule = admission.cpu_schedule(admission.account._schedule_accounted)


def pinned_schedule(scheduler, throttle=False):
    request = admission.base.short_candidate(scheduler)
    if request is None:
        return native_schedule(scheduler, throttle)
    return accounted_schedule(scheduler, throttle, request)[0]


def make_harness(case, observing, profiler="torch", detail_logging=False):
    fixture_harness, short = admission.make_harness(case)
    fixture_harness.vllm_config.profiler_config.profiler = profiler
    fixture_harness.log_stats = detail_logging
    fixture_harness.observability_config.enable_logging_iteration_details = detail_logging
    fixture_harness.use_pp = False
    fixture_harness.get_num_encoder_input_tokens = lambda *_: 0
    fixture_harness.short_prefill_counts = Counter()
    if case == "no_running_decode":
        fixture_harness.running.remove(fixture_harness.requests.pop("decode"))
    elif case == "capacity_bound":
        fixture_harness.prefill_capacity_bound = True
    elif case == "plain_decode":
        fixture_harness.running.remove(fixture_harness.requests.pop("long"))
        fixture_harness.waiting.items.clear()
    elif case == "empty":
        fixture_harness._pause_state = fixture["Pause"].PAUSED_ALL
    for request in fixture_harness.requests.values():
        request.num_output_tokens = max(0, request.num_tokens - request.num_prompt_tokens)
    fixture_harness._make_cached_request_data = MethodType(decode_details, fixture_harness)
    if not observing:
        return fixture_harness, short
    scheduler = observer.CadenceObservedScheduler(fixture_harness)
    return scheduler, short


def copy_fixture(scheduler, harness):
    scheduler.__dict__.update(harness.__dict__)
    for name, value in vars(harness).items():
        if isinstance(value, MethodType) and value.__self__ is harness:
            setattr(scheduler, name, MethodType(value.__func__, scheduler))
    scheduler._rank = 2


def clear_requests(scheduler, token):
    scheduler.requests.clear()
    return token


def main():
    cases = {
        "admitted": (False, "aligned", "mixed", 8175, 5),
        "prefill_cadence": (True, "deferred", "decode", 0, 5),
        "capacity_bound": (True, "capacity_bound", "mixed", 8175, 5),
        "no_running_decode": (True, "no_running_decode", "prefill", 8184, 0),
        "plain_decode": (False, "aligned", "decode", 0, 5),
        "empty": (True, "deferred", "empty", 0, 0),
    }
    records = {}
    with (
        patch.object(parent, "__init__", copy_fixture),
        patch.object(parent, "schedule", pinned_schedule),
        patch.object(admission.base, "short_candidate") as candidate,
        patch.object(admission.Blocks, "get_block_ids", lambda *_args, **_kwargs: [[]]),
    ):
        for case, (throttle, label, shape, prefill, decode) in cases.items():
            baseline, short = make_harness(case, False)
            use_logging = case == "plain_decode"
            observed, seen_short = make_harness(
                case, True, profiler=None if use_logging else "torch", detail_logging=use_logging,
            )
            candidate.return_value = None if case == "plain_decode" else short
            expected = pinned_schedule(baseline, throttle)
            candidate.return_value = None if case == "plain_decode" else seen_short
            with redirect_stdout(io.StringIO()) as stream:
                actual = observed.schedule(throttle)
            assert admission.signature(baseline, expected) == admission.signature(observed, actual), case
            details = actual.iteration_details
            assert (details.num_prefill_tokens, details.num_decode_tokens) == (prefill, decode), (
                case, actual.num_scheduled_tokens,
            )
            counts = json.loads(stream.getvalue().split(" ", 1)[1])["counts"]
            assert counts == {
                "steps": 1, f"{label}_{shape}_steps": 1,
                f"{label}_prefill_tokens": prefill, f"{label}_decode_tokens": decode,
            }, (case, counts)
            records[case] = counts
        try:
            make_harness("plain_decode", True, profiler=None)
        except ValueError as exc:
            assert "requires vLLM iteration details" in str(exc)
        else:
            raise AssertionError("Observer accepted disabled iteration details")
        for method in ("update_from_output", "finish_requests"):
            with patch.object(parent, method, clear_requests):
                observed, _ = make_harness("plain_decode", True)
                candidate.return_value = None
                with (
                    patch.object(observer.time, "monotonic", return_value=10.0),
                    redirect_stdout(io.StringIO()) as stream,
                ):
                    observed.schedule()
                    observed.schedule()
                    assert getattr(observed, method)("original") == "original"
                    assert getattr(observed, method)("original") == "original"
                assert len(stream.getvalue().splitlines()) == 2
                assert json.loads(stream.getvalue().splitlines()[-1].split(" ", 1)[1])["counts"]["steps"] == 2
    print(json.dumps({"passed": True, "real_pinned_schedule_cases": records, "drain_flush_cases": 2}))


if __name__ == "__main__":
    main()
