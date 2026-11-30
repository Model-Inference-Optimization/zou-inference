"""AgentX short-prefill admission accounting for the pinned scheduler."""

from bisect import bisect_left
from collections import Counter
import json
import time
from types import FunctionType

from task4_short_prefill import scheduler as base


WAIT_BUCKETS_MS = (10, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000)


def make_accounted_schedule():
    replace = base.replace_once

    def compile_schedule(source, filename, mode):
        source = replace(
            source,
            "    def schedule_waiting(reserved_request=None):\n",
            "    reservation_outcome = 'other'\n\n"
            "    def schedule_waiting(reserved_request=None):\n"
            "        nonlocal reservation_outcome\n",
        )
        for key in ("admitted", "cache_or_async", "tokens", "kv_allocation"):
            source = replace(
                source,
                f'self.short_prefill_counts["{key}"] += 1',
                f"reservation_outcome = {key!r}",
            )
        source = replace(
            source,
            'self.short_prefill_counts["slots" if num_running >= self.max_num_active_reqs else "tokens"] += 1',
            'reservation_outcome = "slots" if num_running >= self.max_num_active_reqs else "tokens"',
        )
        source = replace(
            source,
            "                    not loads_only and input_budget <= draft_slots\n"
            "                ):\n"
            "                    break\n",
            "                    not loads_only and input_budget <= draft_slots\n"
            "                ):\n"
            "                    if reserved_request is not None and input_budget <= draft_slots:\n"
            "                        reservation_outcome = 'tokens'\n"
            "                    break\n",
        )
        source = replace(
            source,
            "                            if padded_num_tokens > request_token_budget:\n"
            "                                # Prefer to not schedule than schedule un-padded.\n"
            "                                break\n",
            "                            if padded_num_tokens > request_token_budget:\n"
            "                                # Prefer to not schedule than schedule un-padded.\n"
            "                                if reserved_request is not None:\n"
            "                                    reservation_outcome = 'tokens'\n"
            "                                break\n",
        )
        source = replace(
            source,
            '    if defer_prefills:\n        schedule_running("all")\n',
            '    if defer_prefills:\n'
            '        reservation_outcome = "prefill_cadence"\n'
            '        schedule_running("all")\n',
        )
        source = replace(
            source,
            '        if not preempted_reqs:\n'
            '            schedule_waiting(short_request)\n',
            '        if preempted_reqs:\n'
            '            reservation_outcome = "decode_preemption"\n'
            '        else:\n'
            '            schedule_waiting(short_request)\n',
        )
        source = replace(
            source,
            "    return scheduler_output\n",
            "    return scheduler_output, reservation_outcome\n",
        )
        return compile(source, filename, mode)

    # Reuse the exact parent source transform while instrumenting only this
    # scheduler's compiled copy. The parent's native file hash check still runs.
    builder = FunctionType(
        base.make_schedule.__code__,
        dict(base.make_schedule.__globals__, compile=compile_schedule),
    )
    return builder()


_schedule_accounted = make_accounted_schedule()


class AccountedShortPrefillScheduler(base.WorkloadAsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.short_prefill_counts = Counter()
        self._rank = self.parallel_config.data_parallel_rank
        self._admission_wait = {"reserved": Counter(), "ordinary": Counter()}
        self._last_log_time = -float("inf")
        self._last_logged_attempt = 0

    def schedule(self, throttle_prefills=False):
        request = base.short_candidate(self)
        if request is None:
            return super().schedule(throttle_prefills)
        output, outcome = _schedule_accounted(self, throttle_prefills, request)
        self.short_prefill_counts["attempt_steps"] += 1
        self.short_prefill_counts["outcome_" + outcome] += 1
        if request.request_id in output.num_scheduled_tokens:
            kind = "reserved" if outcome == "admitted" else "ordinary"
            wait_ms = max(0.0, 1000 * (time.time() - request.arrival_time))
            bucket = bisect_left(WAIT_BUCKETS_MS, wait_ms)
            upper = WAIT_BUCKETS_MS[bucket] if bucket < len(WAIT_BUCKETS_MS) else "over_30000"
            self._admission_wait[kind][upper] += 1
        self._write_admission_counts()
        self._publish_work()
        return output

    def update_from_output(self, *args, **kwargs):
        result = super().update_from_output(*args, **kwargs)
        if not self.requests:
            self._write_admission_counts(force=True)
        return result

    def finish_requests(self, *args, **kwargs):
        result = super().finish_requests(*args, **kwargs)
        if not self.requests:
            self._write_admission_counts(force=True)
        return result

    def _write_admission_counts(self, force=False):
        attempts = self.short_prefill_counts["attempt_steps"]
        if attempts == self._last_logged_attempt:
            return
        now = time.monotonic()
        if force or now - self._last_log_time >= 1.0:
            print("[task4-short-prefill-admission] " + json.dumps({
                "rank": self._rank,
                "wall_time": time.time(),
                "counts": self.short_prefill_counts,
                "wait_ms_by_bucket_upper_bound": self._admission_wait,
            }, separators=(",", ":")), flush=True)
            self._last_log_time = now
            self._last_logged_attempt = attempts
