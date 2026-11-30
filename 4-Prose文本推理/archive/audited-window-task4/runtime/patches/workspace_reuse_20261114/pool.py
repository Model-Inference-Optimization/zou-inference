"""Bounded tensor storage with explicit producer/consumer stream ownership.

A lease is released only after the complete consumer scope has enqueued its
work. Persistent storage is never passed to captured graphs by the MoE overlay.
This module itself does not choose model output lifetimes.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import prod
import threading
import torch

@dataclass
class _Slot:
    storage: object
    nbytes: int
    active: bool = False
    event: object = None
    producer_stream: object = None

class Lease:
    def __init__(self, pool, slot, tensor):
        self._pool, self._slot, self.tensor = pool, slot, tensor
        self.released = False
    def release(self, consumer_stream=None):
        if self.released:
            raise RuntimeError('Scratch lease released twice')
        self._pool._release(self._slot, consumer_stream)
        self.released = True

class ScratchPool:
    def __init__(self, *, max_cached_bytes=1024**3, max_slots_per_key=2):
        self.max_cached_bytes = int(max_cached_bytes)
        self.max_slots_per_key = int(max_slots_per_key)
        self._slots = {}
        self._lock = threading.Lock()
        self._bytes = 0
        self.counters = dict(allocations=0, reuses=0, live_collision=0,
                             budget_fallback=0, leases=0, cross_stream_waits=0)
    def acquire(self, key, shape, dtype, device, *, capacity_shape=None,
                producer_stream=None):
        shape = tuple(map(int, shape)); capacity_shape = tuple(map(int, capacity_shape or shape))
        if len(shape) != len(capacity_shape) or shape[1:] != capacity_shape[1:]:
            raise ValueError('Scratch trailing dimensions must match capacity')
        if any(n < 0 for n in shape) or prod(shape) > prod(capacity_shape):
            raise ValueError('Scratch shape exceeds fixed capacity')
        device = torch.device(device)
        if device.type == 'cuda' and torch.cuda.is_current_stream_capturing():
            raise RuntimeError('ScratchPool acquisition during CUDA graph capture is forbidden')
        owner = (key, str(device), dtype, capacity_shape)
        required = prod(capacity_shape) * dtype.itemsize
        with self._lock:
            slots = self._slots.setdefault(owner, [])
            slot = next((s for s in slots if not s.active), None)
            if slot is None:
                if len(slots) >= self.max_slots_per_key:
                    self.counters['live_collision'] += 1
                    return None
                if self._bytes + required > self.max_cached_bytes:
                    self.counters['budget_fallback'] += 1
                    return None
                slot = _Slot(torch.empty((prod(capacity_shape),), dtype=dtype, device=device), required)
                slots.append(slot); self._bytes += required
                self.counters['allocations'] += 1
            else:
                self.counters['reuses'] += 1
            slot.active = True
            self.counters['leases'] += 1
        if device.type == 'cuda':
            producer_stream = producer_stream or torch.cuda.current_stream(device)
            # A previous consumer may have run on a separate compute stream.
            # Enqueue a stream wait, never synchronize the host.
            if slot.event is not None:
                producer_stream.wait_event(slot.event)
                self.counters['cross_stream_waits'] += 1
        slot.producer_stream = producer_stream
        return Lease(self, slot, slot.storage[:prod(shape)].view(shape))
    def _release(self, slot, consumer_stream):
        if slot.storage.device.type == 'cuda':
            consumer_stream = consumer_stream or torch.cuda.current_stream(slot.storage.device)
            if consumer_stream.cuda_stream != slot.producer_stream.cuda_stream:
                if slot.event is None:
                    slot.event = torch.cuda.Event(enable_timing=False, blocking=False)
                slot.event.record(consumer_stream)
            else:
                slot.event = None
        with self._lock:
            if not slot.active:
                raise RuntimeError('Inactive scratch slot released')
            slot.active = False
    def status(self):
        with self._lock:
            return dict(self.counters, cached_bytes=self._bytes,
                        active_leases=sum(s.active for slots in self._slots.values() for s in slots),
                        slots=sum(len(v) for v in self._slots.values()))
