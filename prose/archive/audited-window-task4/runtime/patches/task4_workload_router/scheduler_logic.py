"""Opt-in AsyncScheduler subclass. Scheduling/order/math stay upstream."""
import os
import sys
from .telemetry import SnapshotWriter, configured_directory

class TelemetryMixin:
    def __init__(self, *args, **kwargs):
        self._task4_work_writer = None
        self._task4_snapshot_error = False
        self._task4_inflight_prefill = {}
        super().__init__(*args, **kwargs)
        directory = configured_directory()
        if directory is not None:
            rank = self.vllm_config.parallel_config.data_parallel_rank
            self._task4_work_writer = SnapshotWriter(directory, rank)
            self._publish_work(force=True)

    def _publish_work(self, force=False):
        writer = self._task4_work_writer
        if writer is None:
            return
        try:
            writer.publish(self, force=force)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            if not self._task4_snapshot_error:
                print("[task4-workload] snapshot unavailable: " + type(exc).__name__,
                      file=sys.stderr, flush=True)
                self._task4_snapshot_error = True

    def schedule(self, *args, **kwargs):
        output = super().schedule(*args, **kwargs)
        self._publish_work()
        return output

    def _update_after_schedule(self, scheduler_output):
        work = {}
        for rid, amount in scheduler_output.num_scheduled_tokens.items():
            req = self.requests[rid]
            actual = min(amount, max(0, req.num_prompt_tokens-req.num_computed_tokens))
            if actual:
                work[rid] = actual
        if work:
            self._task4_inflight_prefill[id(scheduler_output)] = work
        return super()._update_after_schedule(scheduler_output)

    def update_from_output(self, scheduler_output, *args, **kwargs):
        output = super().update_from_output(scheduler_output, *args, **kwargs)
        self._task4_inflight_prefill.pop(id(scheduler_output), None)
        self._publish_work(force=not self.requests)
        return output

    def add_request(self, *args, **kwargs):
        output = super().add_request(*args, **kwargs)
        self._publish_work()
        return output

    def finish_requests(self, *args, **kwargs):
        output = super().finish_requests(*args, **kwargs)
        self._publish_work(force=True)
        return output

