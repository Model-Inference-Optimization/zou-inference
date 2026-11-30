"""AgentX scheduler cadence counters for a separate diagnostic run."""

from collections import Counter
import json
import time

from task4_short_prefill_accounting.scheduler import AccountedShortPrefillScheduler


class CadenceObservedScheduler(AccountedShortPrefillScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.vllm_config.profiler_config.profiler is None and not (
            self.log_stats and self.observability_config.enable_logging_iteration_details
        ):
            raise ValueError("Cadence observation requires vLLM iteration details")
        self._cadence_counts = Counter()
        self._cadence_last_write = -float("inf")
        self._cadence_last_step = 0

    def schedule(self, throttle_prefills=False):
        if not throttle_prefills:
            stage = "aligned"
        elif self.prefill_capacity_bound:
            stage = "capacity_bound"
        elif any(not request.is_prefill_chunk for request in self.running):
            stage = "deferred"
        else:
            stage = "no_running_decode"

        output = super().schedule(throttle_prefills)
        details = output.iteration_details
        prefill = details.num_prefill_tokens
        decode = details.num_decode_tokens
        if prefill and decode:
            batch = "mixed"
        elif prefill:
            batch = "prefill"
        elif decode:
            batch = "decode"
        else:
            batch = "empty"
        counts = self._cadence_counts
        counts["steps"] += 1
        counts[f"{stage}_{batch}_steps"] += 1
        counts[f"{stage}_prefill_tokens"] += prefill
        counts[f"{stage}_decode_tokens"] += decode
        self._write_cadence_counts()
        return output

    def update_from_output(self, *args, **kwargs):
        output = super().update_from_output(*args, **kwargs)
        if not self.requests:
            self._write_cadence_counts(force=True)
        return output

    def finish_requests(self, *args, **kwargs):
        output = super().finish_requests(*args, **kwargs)
        if not self.requests:
            self._write_cadence_counts(force=True)
        return output

    def _write_cadence_counts(self, force=False):
        steps = self._cadence_counts["steps"]
        if steps == self._cadence_last_step:
            return
        now = time.monotonic()
        if force or now - self._cadence_last_write >= 1.0:
            print("[task4-agentx-cadence] " + json.dumps({
                "rank": self._rank,
                "wall_time": time.time(),
                "counts": self._cadence_counts,
            }, separators=(",", ":")), flush=True)
            self._cadence_last_step = steps
            self._cadence_last_write = now
