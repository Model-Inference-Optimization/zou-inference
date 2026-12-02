"""Request placement uses outstanding prefill tokens and observed prefix reuse."""
import os
import sys
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from task4_affinity import PrefixRouter
from .telemetry import SnapshotReader, configured_directory, request_key
from .request_events import configured_writer

def supported(request):
    return (getattr(request, "prompt_token_ids", None) is not None
            and not getattr(request, "mm_features", None)
            and getattr(request, "prompt_embeds", None) is None
            and not getattr(request, "pooling_params", None)
            and getattr(request, "lora_request", None) is None)

@dataclass
class Pending:
    rank: int
    remaining: float
    predicted_cached: int
    keys: list
    phase: str = "prefill"
    abort_requested: bool = False
    registered_at: float = field(default_factory=time.monotonic)
    first_token_at: float | None = None
    prefill_observed: bool = False

class WorkloadRouter(PrefixRouter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pending = {}
        # Admission hit ratios are diagnostics, not a GPU-wide cache multiplier.
        self.cache_reliability = {}

    def matches(self, keys, ranks, now=None):
        now = time.monotonic() if now is None else now
        result = [0] * ranks
        for depth, key in reversed(keys):
            item = self.entries.get(key)
            if not item:
                continue
            valid = {rank:stamp for rank,stamp in item.items()
                     if 0 <= now-stamp < self.ttl_s}
            if not valid:
                self.entries.pop(key, None)
                continue
            for rank in valid:
                if 0 <= rank < ranks:
                    result[rank] = max(result[rank], depth)
        return result

    def early_admission_feedback(self, snapshots):
        for request_id, pending in self.pending.items():
            if getattr(pending, "early_feedback_seen", False):
                continue
            row = snapshots[pending.rank]["requests"].get(request_key(request_id))
            if row is None or "admitted_local_cached_tokens" not in row:
                continue
            # A new preemption generation needs different feedback semantics.
            if row.get("num_preemptions", 0):
                continue
            actual = row["admitted_local_cached_tokens"]
            self.invalidate_missed_prefix(pending, actual)
            pending.early_feedback_seen = True
            self.counts["early_admission_feedback"] += 1
            if actual < pending.predicted_cached:
                self.counts["early_cache_miss_feedback"] += 1
                self.counts["early_mispredicted_tokens"] += pending.predicted_cached - actual

    def choose_work(self, keys, prompt_tokens, loads, snapshots, tie_start=0, now=None):
        self.early_admission_feedback(snapshots)
        count = len(loads)
        matches = self.matches(keys, count, now)
        scores = []
        # Build once per dispatch, instead of hashing every pending ID per rank.
        pending_by_rank = [{} for _ in range(count)]
        for req_id, pending in self.pending.items():
            if 0 <= pending.rank < count:
                pending_by_rank[pending.rank][request_key(req_id)] = pending
        for rank, (waiting, running, kv, inflight) in enumerate(loads):
            snapshot = snapshots[rank]
            # A decode slot costs one equal share of a prefill token budget.
            # This is a tunable policy prior, not a measured execution-time model.
            unit = max(1., snapshot["token_budget"] / max(1, snapshot["max_seqs"]))
            rows = snapshot["requests"]
            orphans = snapshot["orphan_requests"]
            pending_rows = pending_by_rank[rank]
            outstanding = sum(orphans.values())
            for key, row in rows.items():
                remaining = row["remaining"]
                pending = pending_rows.get(key)
                # add_request() sees all tokens before cache admission. That
                # raw prompt length is not a cache miss and must not erase a
                # known affinity estimate merely because telemetry refreshed.
                # Once cache lookup/scheduling or preemption has occurred,
                # scheduler work is authoritative, including actual misses.
                if row.get("admission_pending", False) and pending is not None:
                    remaining = min(remaining, pending.remaining)
                outstanding += remaining
            represented = len(rows)
            for key, pending in pending_rows.items():
                if key not in rows and key not in orphans:
                    outstanding += pending.remaining
                    represented += 1
            effective_count = max(represented, waiting+running, inflight)
            outstanding += effective_count * unit
            outstanding += waiting * 6. * max(0., max(kv,snapshot["kv"]) - .5) * unit
            predicted = min(max(0,prompt_tokens-1), matches[rank])
            new_work = max(1, prompt_tokens-predicted)
            scores.append(outstanding+new_work)
        chosen = min(range(count), key=lambda rank:(scores[rank],(rank-tie_start)%count))
        return chosen, matches[chosen], scores

    def register(self, request_id, rank, prompt_tokens, predicted_cached, keys,
                 event_writer=None, route_source="upstream"):
        if request_id in self.pending:
            return
        predicted_cached = min(max(0,prompt_tokens-1), predicted_cached)
        self.pending[request_id] = Pending(rank,max(1,prompt_tokens-predicted_cached),
                                           predicted_cached,keys)
        if event_writer is not None:
            event_writer.emit("route",request_id,rank=rank,prompt_tokens=prompt_tokens,
                predicted_local_prefix_tokens=predicted_cached,route_source=route_source,
                pending=len(self.pending))
        # Do not publish uncomputed prompt suffixes as reusable cache.

    def invalidate_missed_prefix(self, pending, actual_local):
        # The feedback describes this exact prefix at admission time. Do not
        # punish other histories on the rank or a newer completed refill.
        for depth, key in pending.keys:
            if actual_local < depth <= pending.predicted_cached:
                item = self.entries.get(key)
                if item is None:
                    continue
                stamp = item.get(pending.rank)
                if stamp is not None and stamp <= pending.registered_at:
                    item.pop(pending.rank)
                    self.counts["invalidated_prefix_entries"] += 1
                    if not item:
                        self.entries.pop(key, None)

    def observe(self, output, event_writer=None):
        pending = self.pending.get(output.request_id)
        if pending is None:
            return
        stats = getattr(output, "prefill_stats", None)
        if stats is not None and not pending.prefill_observed:
            pending.prefill_observed = True
            actual = max(0,int(getattr(stats,"num_local_cached_tokens",stats.num_cached_tokens)))
            if pending.predicted_cached:
                ratio = min(1.,actual/pending.predicted_cached)
                previous = self.cache_reliability.get(pending.rank,1.)
                self.cache_reliability[pending.rank] = .75*previous+.25*ratio
            self.counts["prefill_feedback"] += 1
            self.counts["predicted_cached_tokens"] += pending.predicted_cached
            self.counts["actual_cached_tokens"] += actual
            self.counts["external_cached_tokens"] += max(
                0,int(getattr(stats,"num_external_cached_tokens",0)))
            self.invalidate_missed_prefix(pending, actual)
            if event_writer is not None:
                event_writer.emit("prefill",output.request_id,rank=pending.rank,
                    predicted_local_prefix_tokens=pending.predicted_cached,
                    actual_local_cached_tokens=actual,actual_external_cached_tokens=max(
                        0,int(getattr(stats,"num_external_cached_tokens",0))))
        if getattr(output, "new_token_ids", None) and pending.first_token_at is None:
            pending.first_token_at = time.monotonic()
            if pending.phase == "prefill":
                pending.remaining, pending.phase = 0., "decode"
                self.remember(pending.keys, pending.rank)
            if event_writer is not None:
                event_writer.emit("first_token",output.request_id,rank=pending.rank,
                    ttft_ms=round((pending.first_token_at-pending.registered_at)*1000,3))
        if getattr(output, "finished", False):
            self.finish([output.request_id],event_writer)

    def finish(self, request_ids, event_writer=None):
        for request_id in request_ids:
            pending=self.pending.pop(request_id,None)
            if pending is not None and event_writer is not None:
                event_writer.emit("finish",request_id,rank=pending.rank,
                    elapsed_ms=round((time.monotonic()-pending.registered_at)*1000,3),
                    had_first_token=pending.first_token_at is not None,
                    abort_requested=pending.abort_requested,pending=len(self.pending))

def install_on(cls, reader_factory=None):
    original_route = cls.get_core_engine_for_request
    if getattr(original_route,"_task4_workload",False):
        return
    if getattr(original_route,"_task4_affinity",False):
        raise RuntimeError("Use workload routing instead of the old affinity wrapper")
    original_outputs = cls.process_engine_outputs
    original_abort = cls.abort_requests_async
    def context(client):
        router = getattr(client,"_task4_workload_router",None)
        if router is None:
            client._task4_workload_router = router = WorkloadRouter()
            directory = configured_directory()
            client._task4_work_reader = (reader_factory() if reader_factory else
                                        SnapshotReader(directory) if directory else None)
            client._task4_work_event_writer = configured_writer()
        return router,client._task4_work_reader,client._task4_work_event_writer

    def route(self, request):
        router,reader,event_writer = context(self)
        if request.request_id in self.reqs_in_flight:
            return original_route(self,request)
        keys = router.fingerprints(request) if supported(request) else []
        explicit = request.data_parallel_rank
        selected,depth = None,0
        route_source = "explicit" if explicit is not None else "upstream"
        eligible = (explicit is None and supported(request) and not request.resumable
                    and self.client_count == 1)
        loads = []
        for i,(waiting,running,kv) in enumerate(self.lb_engines):
            inflight = self.client_count*self.engine_inflight[self.core_engines[i]]
            loads.append((waiting,running,kv,inflight))
        if eligible:
            snapshots = reader.read(len(loads)) if reader is not None else None
            if snapshots is not None:
                selected,depth,_ = router.choose_work(
                    keys,len(request.prompt_token_ids),loads,snapshots,
                    getattr(self,"eng_start_index",0))
                router.counts["workload_routes"] += 1
                route_source = "workload_score"
            else:
                # Retains existing affinity behavior without trusting stale work.
                legacy_loads=[max(w+r,n)+w*6.*max(0.,kv-.5) for w,r,kv,n in loads]
                selected,depth = router.choose(keys,legacy_loads)
                router.counts["stale_snapshot_fallback"] += 1
                route_source = "stale_snapshot_fallback"
        if selected is not None:
            request.data_parallel_rank = selected
        try:
            engine = original_route(self,request)
        finally:
            request.data_parallel_rank = explicit
        rank = self.core_engines.index(engine)
        if selected is not None:
            self.lb_engines[rank][0] += self.client_count
            self.eng_start_index = (getattr(self,"eng_start_index",0)+1)%len(loads)
        if supported(request) and not request.resumable:
            router.register(request.request_id,rank,len(request.prompt_token_ids),
                            depth,keys,event_writer,route_source)
        router.counts["requests"] += 1
        if router.counts["requests"]<=8 or router.counts["requests"]%128==0:
            print("[task4-workload] "+json.dumps({
                "rank":rank,"matched_prefix_tokens":depth,
                "pending":len(router.pending),"counts":dict(router.counts)}),
                file=sys.stderr,flush=True)
        return engine

    async def process_outputs(self, outputs):
        # Observe prefill completion before upstream clears routing identities.
        router,_,event_writer = context(self)
        for output in outputs.outputs:
            router.observe(output,event_writer)
        router.finish(outputs.finished_requests or (),event_writer)
        await original_outputs(self,outputs)

    async def abort(self, request_ids):
        await original_abort(self,request_ids)
        router,_,event_writer = context(self)
        # Abort enqueue is not GPU completion. Keep the charge until the engine's
        # finished acknowledgement, which upstream emits for aborted requests.
        for req_id in request_ids:
            if req_id in router.pending:
                router.pending[req_id].abort_requested=True
                if event_writer is not None:
                    event_writer.emit("abort_requested",req_id,rank=router.pending[req_id].rank)

    route._task4_workload=True
    cls.get_core_engine_for_request=route
    cls.process_engine_outputs=staticmethod(process_outputs)
    cls.abort_requests_async=abort

def verify_upstream():
    import hashlib
    from pathlib import Path
    import vllm
    root = Path(vllm.__file__).parent
    pins = json.loads((Path(__file__).parent/"source-pins.json").read_text())
    mismatches = [name for name, digest in pins.items()
                  if hashlib.sha256((root/name).read_bytes()).hexdigest() != digest]
    if mismatches:
        raise RuntimeError("Workload router upstream changed: " + ", ".join(mismatches))

def install():
    if os.environ.get("TASK4_WORKLOAD_ROUTER")!="1":
        return
    from vllm.v1.engine.core_client import DPLBAsyncMPClient
    verify_upstream()
    install_on(DPLBAsyncMPClient)
    print("[task4-workload] placement installed",file=sys.stderr,flush=True)
