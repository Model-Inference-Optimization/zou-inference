"""Bounded best-fit gather scratch; full consumer lifetimes remain with caller.

CUDA tensors never enter captured graphs. Slots are independent by ubatch,
workspace lane and communicator, while call role, producer stream and shape
no longer fragment storage. An event is recorded even for same-stream uses:
future leases can arrive on a different producer stream.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import prod
import threading
import torch


def capacity_bytes(required):
    required=max(1,int(required))
    base=1 << (required.bit_length()-1)
    quantum=max(256,base//4)
    return ((required+quantum-1)//quantum)*quantum


def owner_domain(key):
    # Existing gather key: marker, (ubatch,workspace_lane), stream, comm,
    # call_index, tensor_index. Active leases distinguish simultaneous roles.
    if not isinstance(key,tuple) or len(key)!=6 or key[0]!='moe-gather':
        raise ValueError('Expected the reviewed MoE gather ownership key')
    return (key[0],key[1],key[3])


class StreamFence:
    def __init__(self,event_factory=None):
        self.event=None
        self.event_factory=event_factory
    def wait(self,producer):
        if self.event is not None:
            producer.wait_event(self.event)
            return True
        return False
    def record(self,consumer):
        if self.event is None:
            self.event=(self.event_factory() if self.event_factory is not None
                        else torch.cuda.Event(enable_timing=False,blocking=False))
        self.event.record(consumer)
    def completed(self):
        return self.event is None or self.event.query()


@dataclass(eq=False)
class Slot:
    storage: object
    nbytes: int
    active: bool=False
    fence: object=None


class Lease:
    def __init__(self,pool,slot,tensor):
        self.pool,self.slot,self.tensor=pool,slot,tensor
        self.released=False
    def release(self,consumer_stream=None):
        if self.released:raise RuntimeError('Gather lease released twice')
        self.pool.release(self.slot,consumer_stream)
        self.released=True


class GatherBestFitPool:
    def __init__(self,*,max_cached_bytes=1024**3):
        self.max_cached_bytes=int(max_cached_bytes)
        if self.max_cached_bytes<1:raise ValueError('Positive pool budget required')
        self._slots={};self._bytes=0;self._lock=threading.Lock()
        self.counters=dict(allocations=0,reuses=0,leases=0,live_collision=0,
            budget_fallback=0,cross_stream_waits=0,nonblocking_evictions=0,
            requested_bytes=0,legacy_capacity_bytes=0,peak_cached_bytes=0)
    def _evict_completed(self,needed):
        # No host/device synchronization. Unfinished consumers remain resident.
        candidates=sorted(((slot.nbytes,owner,slot) for owner,slots in self._slots.items()
            for slot in slots if not slot.active and slot.fence.completed()),
            key=lambda item:item[0],reverse=True)
        for _,owner,slot in candidates:
            if self._bytes+needed<=self.max_cached_bytes:break
            self._slots[owner].remove(slot);self._bytes-=slot.nbytes
            self.counters['nonblocking_evictions']+=1
    def acquire(self,key,shape,dtype,device,*,capacity_shape=None,producer_stream=None):
        shape=tuple(map(int,shape));device=torch.device(device)
        if any(n<0 for n in shape):raise ValueError('Negative gather shape')
        if capacity_shape is not None and prod(shape)>prod(capacity_shape):
            raise ValueError('Gather exceeds caller envelope')
        cuda=device.type=='cuda'
        if cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Gather pool forbidden during capture')
        required=prod(shape)*dtype.itemsize
        requested=capacity_bytes(required)
        owner=(owner_domain(key),str(device),dtype)
        producer_stream=(producer_stream or torch.cuda.current_stream(device)) if cuda else None
        with self._lock:
            slots=self._slots.setdefault(owner,[])
            available=[slot for slot in slots if not slot.active and slot.nbytes>=required]
            slot=min(available,key=lambda s:s.nbytes,default=None)
            if slot is None:
                if self._bytes+requested>self.max_cached_bytes:self._evict_completed(requested)
                if self._bytes+requested>self.max_cached_bytes:
                    self.counters['budget_fallback']+=1
                    return None
                numel=(requested+dtype.itemsize-1)//dtype.itemsize
                storage=torch.empty((numel,),dtype=dtype,device=device)
                slot=Slot(storage,numel*dtype.itemsize,fence=StreamFence())
                # _evict_completed can replace/remove the previously empty list.
                self._slots.setdefault(owner,[]).append(slot)
                self._bytes+=slot.nbytes;self.counters['allocations']+=1
                self.counters['peak_cached_bytes']=max(self.counters['peak_cached_bytes'],self._bytes)
            else:self.counters['reuses']+=1
            slot.active=True;self.counters['leases']+=1
            self.counters['requested_bytes']+=required
            self.counters['legacy_capacity_bytes']+=prod(capacity_shape or shape)*dtype.itemsize
        if cuda and slot.fence.wait(producer_stream):self.counters['cross_stream_waits']+=1
        return Lease(self,slot,slot.storage[:prod(shape)].view(shape))
    def release(self,slot,consumer_stream):
        if slot.storage.device.type=='cuda':
            consumer_stream=consumer_stream or torch.cuda.current_stream(slot.storage.device)
            slot.fence.record(consumer_stream)
        with self._lock:
            if not slot.active:raise RuntimeError('Inactive gather lease released')
            slot.active=False
    def status(self):
        with self._lock:
            return dict(self.counters,cached_bytes=self._bytes,
                active_leases=sum(s.active for slots in self._slots.values() for s in slots),
                slots=sum(len(slots) for slots in self._slots.values()),
                owner_domains=len(self._slots),capacity_policy='actual bytes, quarter-octave best fit',
                max_cached_bytes=self.max_cached_bytes)
