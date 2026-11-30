"""Dedicated attention scratch owner per model layer, device and CUDA stream."""
from threading import RLock

class StreamRunnerPool:
    def __init__(self):
        self._lock=RLock()
        self._owners={}
        self._runners={}
    def get(self,owner,device,stream_id,factory):
        if not isinstance(stream_id,int):
            raise TypeError("Native stream handle must be an integer")
        key=(id(owner),str(device),stream_id)
        with self._lock:
            self._owners[id(owner)]=owner
            if key not in self._runners:
                self._runners[key]=factory()
            return self._runners[key]
    def snapshot(self):
        with self._lock:
            return {"layer_owners":len(self._owners),"independent_runners":len(self._runners),
                    "scope":"one scratch owner per layer/device/stream"}
