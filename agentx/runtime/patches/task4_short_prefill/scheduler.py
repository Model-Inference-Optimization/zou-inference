"""AgentX-only scheduler derived from the pinned vLLM schedule method."""

from collections import Counter
import hashlib
import inspect
from itertools import islice
import json
from pathlib import Path
import time

from task4_workload_router.scheduler import WorkloadAsyncScheduler
from vllm.v1.core.sched import scheduler as native

SCHEDULER_SHA256 = "7dada16d9fe3e72a00da95dd4949c3b705d47b58056077fa0defd582ea593a45"
MAX_SHORT_TOKENS = 2048
MAX_WAIT_SECONDS = 30.0


def short_candidate(scheduler):
    if (not scheduler.waiting or scheduler.kv_holding_waiting
            or scheduler.async_kv_waiting or scheduler._pause_state != native.PauseState.UNPAUSED
            or not scheduler.cache_aware_window
            or scheduler.ec_connector is not None or scheduler.aux_output_connector is not None
            or scheduler.lora_config is not None or scheduler.need_mamba_block_aligned_split
            or (scheduler.connector is not None
                and scheduler.connector.supports_divergent_local_hybrid_hits)):
        return None
    if not any(r.is_prefill_chunk for r in scheduler.running):
        return None

    now = time.time()
    for request in islice(scheduler.waiting, scheduler.cache_aware_window):
        if (request.status != native.RequestStatus.WAITING or request.num_computed_tokens
                or request.num_preemptions or request.num_stale_output_tokens
                or request.resumable or request.has_encoder_inputs or request.use_structured_output
                or now - request.arrival_time >= MAX_WAIT_SECONDS):
            break
        if not scheduler.kv_cache_manager.prefix_cache_lookup_enabled(request):
            continue
        hit = scheduler.kv_cache_manager.get_num_cached_tokens(request)
        hit = min(hit, request.get_max_cache_hit_length())
        replay = scheduler.prefix_replay_tokens
        if hit > replay and 0 < request.num_tokens - hit + replay <= MAX_SHORT_TOKENS:
            return request
    return None


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError("Unexpected upstream scheduling source: " + old.splitlines()[0])
    return source.replace(old, new)


def indent(source, spaces):
    return "".join(" " * spaces + line if line.strip() else line for line in source.splitlines(keepends=True))


def make_schedule():
    path = Path(inspect.getsourcefile(native.Scheduler))
    if hashlib.sha256(path.read_bytes()).hexdigest() != SCHEDULER_SHA256:
        raise RuntimeError("Task4 short-prefill scheduler source changed")
    source = inspect.getsource(native.Scheduler.schedule)
    source = "".join(line[4:] if line.startswith("    ") else line for line in source.splitlines(keepends=True))
    source = replace_once(source, "def schedule(self, throttle_prefills: bool = False)", 
                          "def schedule(self, throttle_prefills: bool, short_request)")
    prefix, runs = source.split("    # First, schedule the RUNNING requests.\n", 1)
    runs, waits = runs.split("    # Record the LoRAs of all running requests", 1)
    waits = "    # Record the LoRAs of all running requests" + waits
    waits, tail = waits.split("    # Check if the scheduling constraints are satisfied.\n", 1)

    runs = replace_once(runs, "        request = self.running[req_index]\n", """        request = self.running[req_index]
        if (phase == "decode" and request.is_prefill_chunk
                or phase == "remaining" and request.request_id in num_scheduled_tokens):
            req_index += 1
            continue
""")
    runs = replace_once(runs, "                # A deferred free will not help with immediate allocation.\n", """                # FCFS may select an entry already staged by a previous pass.
                # Defer that eviction so the current output remains valid.
                if preempted_req.request_id in num_scheduled_tokens:
                    break

                # A deferred free will not help with immediate allocation.
""")
    runs = ("""    def schedule_running(phase):
        nonlocal token_budget, input_budget, encoder_compute_budget, drafts_needed, prefill_scheduled
""" + indent(runs, 4))

    waits = replace_once(waits, "        if self.cache_aware_window and not defer_prefills:\n",
                         "        if reserved_request is None and self.cache_aware_window and not defer_prefills:\n")
    waits = replace_once(waits, "            if not loads_only:\n", """            if reserved_request is not None:
                if loads_only:
                    self.short_prefill_counts["slots" if num_running >= self.max_num_active_reqs else "tokens"] += 1
                    break
                request_queue = self.waiting
            elif not loads_only:
""")
    waits = replace_once(waits, "            request = request_queue.peek_request()\n",
                          "            request = reserved_request if reserved_request is not None else request_queue.peek_request()\n")
    waits = replace_once(waits, "                # Include encoder inputs needed to replay the prefix tail.\n", """                if reserved_request is not None:
                    actual = request.num_tokens - num_computed_tokens
                    if not window_loaded:
                        actual += min(self.prefix_replay_tokens, num_computed_tokens)
                    if load_kv_async or not num_computed_tokens or actual > MAX_SHORT_TOKENS:
                        self.short_prefill_counts["cache_or_async"] += 1
                        break
                    limit = min(token_budget, input_budget - draft_slots, MAX_SHORT_TOKENS)
                    if 0 < long_prefill_token_threshold:
                        limit = min(limit, long_prefill_token_threshold)
                    if actual > limit:
                        self.short_prefill_counts["tokens"] += 1
                        break

                # Include encoder inputs needed to replay the prefix tail.
""")
    # The selected request can be behind the FCFS head. On an ineligible
    # attempt, leave its queue position intact and resume the ordinary pass.
    waits = "".join(
        ((len(line) - len(line.lstrip())) * " " + 'if reserved_request is not None:\n'
         + (len(line) - len(line.lstrip()) + 4) * " " + 'break\n' + line)
        if line.strip() == "skip_request(request_queue)" else line
        for line in waits.splitlines(keepends=True)
    )
    waits = replace_once(waits, "            if new_blocks is None:\n", """            if new_blocks is None:
                if reserved_request is not None:
                    self.short_prefill_counts["kv_allocation"] += 1
""")
    waits = replace_once(waits, "            request = request_queue.pop_request()\n            self.deferred_waiting.discard(request)\n", """            if reserved_request is None:
                request = request_queue.pop_request()
            else:
                request_queue.remove_request(request)
                self.short_prefill_counts["admitted"] += 1
                self.short_prefill_counts["admitted_tokens"] += num_new_tokens
            self.deferred_waiting.discard(request)
""")
    waits = replace_once(waits, "        # re-queue requests skipped in this pass ahead of older skipped items.\n", """            if reserved_request is not None:
                break

        # re-queue requests skipped in this pass ahead of older skipped items.
""")
    waits = replace_once(waits, "        if not defer_prefills:\n", "        if reserved_request is None and not defer_prefills:\n")
    waits = ("""    def schedule_waiting(reserved_request=None):
        nonlocal token_budget, input_budget, encoder_compute_budget, drafts_needed, has_sync_kv_loads
""" + indent(waits, 4))
    body = """
    if defer_prefills:
        schedule_running("all")
    else:
        schedule_running("decode")
        if not preempted_reqs:
            schedule_waiting(short_request)
        schedule_running("remaining")
        if (short_request.request_id in num_scheduled_tokens
                and any(r.is_prefill_chunk for r in scheduled_running_reqs)):
            self.short_prefill_counts["mixed_batches"] += 1
    schedule_waiting()

    # Check if the scheduling constraints are satisfied.
"""
    compiled = compile(prefix + runs + waits + body + tail, str(path) + " [Task4 short prefill]", "exec")
    namespace = dict(vars(native), MAX_SHORT_TOKENS=MAX_SHORT_TOKENS)
    exec(compiled, namespace)
    return namespace["schedule"]


_schedule_short = make_schedule()


class ShortPrefillScheduler(WorkloadAsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.short_prefill_counts = Counter()
        self.short_prefill_rank = self.parallel_config.data_parallel_rank
        print("[task4-short-prefill] " + json.dumps({
            "rank": self.short_prefill_rank, "window": self.cache_aware_window,
            "max_short_tokens": MAX_SHORT_TOKENS, "swa_replay": self.prefix_replay_tokens,
            "source_sha256": SCHEDULER_SHA256,
        }), flush=True)

    def schedule(self, throttle_prefills=False):
        request = short_candidate(self)
        if request is None:
            return super().schedule(throttle_prefills)
        self.short_prefill_counts["attempt_steps"] += 1
        output = _schedule_short(self, throttle_prefills, request)
        self._publish_work()
        attempts = self.short_prefill_counts["attempt_steps"]
        if attempts == 1 or attempts % 32 == 0:
            print("[task4-short-prefill] " + json.dumps({
                "rank": self.short_prefill_rank, "counts": self.short_prefill_counts,
            }), flush=True)
        return output
