"""General token-prefix placement; never changes token content or KV lookup."""
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict, Counter

class PrefixRouter:
    def __init__(self, max_entries=131072, ttl_s=3600, stride=1024, min_prefix=2048):
        self.entries = OrderedDict()
        self.max_entries, self.ttl_s = max_entries, ttl_s
        self.stride, self.min_prefix = stride, min_prefix
        self.counts = Counter()

    def fingerprints(self, request):
        ids = getattr(request, "prompt_token_ids", None)
        # Pure token prompts only. Avoid embedding/MM/adapter namespace ambiguity.
        if ids is None or getattr(request, "mm_features", None) or getattr(request, "prompt_embeds", None) is not None or getattr(request, "pooling_params", None):
            return []
        lora = getattr(request, "lora_request", None)
        if lora is not None:
            return []  # Upstream placement until adapter revision identities are available.
        import numpy as np
        a = np.asarray(ids, dtype="<i4")
        if a.ndim != 1 or len(a) < self.min_prefix:
            return []
        ns = json.dumps({"cache_salt":getattr(request, "cache_salt", None)}, sort_keys=True).encode()
        h = hashlib.blake2b(digest_size=24)
        h.update(len(ns).to_bytes(8, "little")); h.update(ns)
        out = []
        for start in range(0, len(a) - self.stride + 1, self.stride):
            h.update(a[start:start+self.stride].tobytes())
            end = start + self.stride
            if end >= self.min_prefix:
                out.append((end, h.digest()))
        return out

    def choose(self, keys, loads, now=None):
        now = time.monotonic() if now is None else now
        matches = [0] * len(loads)
        for depth, key in reversed(keys):
            item = self.entries.get(key)
            if not item:
                continue
            valid = {r:t for r,t in item.items() if now-t < self.ttl_s}
            if not valid:
                self.entries.pop(key, None)
                continue
            for rank in valid:
                if rank < len(loads):
                    matches[rank] = max(matches[rank], depth)
        if not any(matches):
            self.counts["miss"] += 1
            return None, 0
        # Dispatch history is a placement hint, not evidence of resident KV.
        # At most eight in-flight requests of affinity credit; overload escapes.
        best = min(range(len(loads)),
                   key=lambda r:(loads[r]-(min(8., 2.+matches[r]/8192.) if matches[r] else 0.), -matches[r], r))
        if matches[best] < self.min_prefix:
            self.counts["overload_escape"] += 1
            return None, 0
        self.counts["prefix_affinity"] += 1
        return best, matches[best]

    def remember(self, keys, rank, now=None):
        now = time.monotonic() if now is None else now
        for _, key in keys:
            item = self.entries.setdefault(key, {})
            item[rank] = now
            self.entries.move_to_end(key)
        while len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)

def install_on(cls):
    original = cls.get_core_engine_for_request
    if getattr(original, "_task4_affinity", False):
        return
    def route(self, request):
        if request.request_id in self.reqs_in_flight:
            return original(self, request)
        router = getattr(self, "_task4_prefix_router", None)
        if router is None:
            self._task4_prefix_router = router = PrefixRouter()
        keys = router.fingerprints(request)
        explicit = request.data_parallel_rank
        rank = None
        depth = 0
        if explicit is None and keys:
            loads = []
            for i, (waiting, running, kv) in enumerate(self.lb_engines):
                n = max(self.client_count*self.engine_inflight[self.core_engines[i]],
                        waiting+running)
                n += waiting*6.*max(0., kv-.5)
                loads.append(n)
            rank, depth = router.choose(keys, loads)
        if rank is not None:
            request.data_parallel_rank = rank
        try:
            engine = original(self, request)
        finally:
            request.data_parallel_rank = explicit
        selected = self.core_engines.index(engine)
        if rank is not None:
            self.lb_engines[selected][0] += self.client_count
        if keys:
            router.remember(keys, selected)
        router.counts["requests"] += 1
        # No prompts, token IDs, cache salts or credentials in telemetry.
        if router.counts["requests"] <= 8 or router.counts["requests"] % 64 == 0:
            print("[task4-affinity] "+json.dumps({"rank":selected,
                  "matched_prefix_tokens":depth,"entries":len(router.entries),
                  "counts":dict(router.counts)}), flush=True, file=sys.stderr)
        return engine
    route._task4_affinity = True
    cls.get_core_engine_for_request = route

def install():
    from vllm.v1.engine.core_client import DPLBAsyncMPClient
    install_on(DPLBAsyncMPClient)
    print("[task4-affinity] token-prefix placement installed", flush=True, file=sys.stderr)
