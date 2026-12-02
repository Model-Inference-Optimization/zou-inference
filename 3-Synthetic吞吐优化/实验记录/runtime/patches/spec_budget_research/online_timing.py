"""Bounded nonblocking event ring for real target/sampling/draft costs.

Event factories are injected, allowing CPU tests to prove no synchronize call.
No torch import or GPU allocation occurs on module import.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

from budget_policy import CostSample, Route


@dataclass(frozen=True)
class BatchTimingInfo:
    route: Route
    num_tokens: int
    num_requests: int
    mean_context: float
    mixed_prefill: bool


@dataclass
class _Events:
    target_start: Any
    target_end: Any
    draft_start: Any
    draft_end: Any
    info: BatchTimingInfo | None = None
    target_finished: bool = False
    draft_started: bool = False
    usable: bool = False


class OnlineTimingRing:
    def __init__(self, event_factory: Callable, sample_every: int = 8,
                 capacity: int = 8):
        if sample_every < 1 or capacity < 1:
            raise ValueError("Invalid timing ring settings")
        self.event_factory = event_factory
        self.sample_every, self.capacity = sample_every, capacity
        self.free: list[_Events] = []
        self.pending: deque[_Events] = deque()
        self.active: _Events | None = None
        self.created = self.steps = self.completed = self.skipped_full = self.cancelled = 0

    def target_start(self, info: BatchTimingInfo) -> bool:
        self.steps += 1
        if self.active is not None:
            self.cancel()
        if (self.steps - 1) % self.sample_every:
            return False
        if self.free:
            events = self.free.pop()
        elif self.created < self.capacity:
            events = _Events(*(self.event_factory() for _ in range(4)))
            self.created += 1
        else:
            self.skipped_full += 1
            return False
        events.info, events.target_finished, events.draft_started, events.usable = info, False, False, False
        events.target_start.record()
        self.active = events
        return True

    def target_end(self) -> None:
        if self.active is not None and not self.active.target_finished:
            self.active.target_end.record()
            self.active.target_finished = True

    def draft_start(self) -> None:
        if self.active is not None and self.active.target_finished:
            self.active.draft_start.record()
            self.active.draft_started = True

    def draft_end(self) -> None:
        if self.active is not None:
            if not self.active.draft_started:
                self.cancel()
                return
            self.active.draft_end.record()
            self.active.usable = True
            self.pending.append(self.active)
            self.active = None

    def cancel(self) -> None:
        if self.active is not None:
            # Drain the event only after its completion marker is ready. An event
            # with GPU work in flight is never recycled or waited on from the CPU.
            self.active.draft_end.record()
            self.active.usable = False
            self.pending.append(self.active)
            self.active = None
            self.cancelled += 1

    def poll(self) -> list[CostSample]:
        result: list[CostSample] = []
        while self.pending and self.pending[0].draft_end.query():
            events = self.pending.popleft()
            info = events.info
            if events.usable and info is not None:
                result.append(CostSample(
                    info.route, info.num_tokens, info.num_requests,
                    info.mean_context, info.mixed_prefill,
                    events.target_start.elapsed_time(events.target_end),
                    events.target_end.elapsed_time(events.draft_start),
                    events.draft_start.elapsed_time(events.draft_end),
                ))
                self.completed += 1
            events.info = None
            self.free.append(events)
        return result

    def summary(self) -> dict:
        return {"sample_every": self.sample_every, "capacity": self.capacity,
                "created_event_groups": self.created, "steps": self.steps,
                "completed": self.completed, "pending": len(self.pending),
                "cancelled": self.cancelled, "skipped_full": self.skipped_full,
                "cpu_synchronization": False}
