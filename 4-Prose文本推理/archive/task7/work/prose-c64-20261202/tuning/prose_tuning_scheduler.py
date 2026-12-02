"""Task-local idle-boundary scheduler tuning; preserves native scheduling."""

from __future__ import annotations

import os

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from tuning_control import IdleControl


class TunableDecodeFirstScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._prose_pending_outputs = set()
        self._prose_control = IdleControl(self, os.environ.get("PROSE_SCHED_CONTROL"))

    def add_request(self, request) -> None:
        # EngineCore may sleep while idle: load the epoch BEFORE the first
        # request enters waiting, rather than waiting for an empty schedule().
        self._prose_control.apply_if_idle(self)
        return super().add_request(request)

    def schedule(self, throttle_prefills: bool = False):
        self._prose_control.apply_if_idle(self)
        # Stable partition matches the already measured DecodeFirstScheduler.
        self.running[:] = (
            [request for request in self.running if not request.is_prefill_chunk]
            + [request for request in self.running if request.is_prefill_chunk]
        )
        output = super().schedule(throttle_prefills=throttle_prefills)
        if output.num_scheduled_tokens:
            self._prose_pending_outputs.add(id(output))
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        # An aborted request may leave queues empty while async GPU work is
        # pending. Do not cross an epoch until its native output was processed.
        result = super().update_from_output(scheduler_output, model_runner_output)
        self._prose_pending_outputs.discard(id(scheduler_output))
        return result
