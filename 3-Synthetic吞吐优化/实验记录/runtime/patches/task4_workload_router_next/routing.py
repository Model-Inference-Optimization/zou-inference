"""Context-weighted residual placement; request tokens/namespace/KV semantics unchanged.

Work is a query-count prior plus query-key-pair attention/indexer work normalized
by measured GPU shape coverage's 65536-key reference. This is not a fitted latency
model. It does not infer external CPU-cache residency from a previous local miss.
"""
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from task4_workload_router import routing as parent
from task4_workload_router.telemetry import request_key

ROOT = Path("/home/zoujiarui/aiinfra/task4")
CONTEXT_NORMALIZER = 65536.0

def residual_work(prompt, remaining):
    """Query count + average compressed/full context exposure, no timing claim.

    For uncached residual r and prompt L, average causal context is L-r/2.
    A fixed normalization combines linear model work and dense indexer exposure.
    The true model has multiple attention compression factors; next fit needs
    point-level traces. This prior corrects zero context sensitivity only.
    """
    prompt, remaining = float(prompt), float(remaining)
    if not math.isfinite(prompt) or not math.isfinite(remaining):
        raise ValueError("Finite nonnegative work required")
    prompt, remaining = max(0.0,prompt), max(0.0,remaining)
    remaining = min(prompt,remaining)
    return remaining * (1.0 + max(0.0,prompt - remaining/2.0)/CONTEXT_NORMALIZER)

class WorkloadRouter(parent.WorkloadRouter):
    def choose_work(self, keys, prompt_tokens, loads, snapshots, tie_start=0, now=None):
        count=len(loads)
        if len(snapshots)!=count or not count:
            raise ValueError("One snapshot per rank required")
        matches=self.matches(keys,count,now)
        pending_by_rank=[{} for _ in range(count)]
        for req_id,pending in self.pending.items():
            if 0<=pending.rank<count:
                pending_by_rank[pending.rank][request_key(req_id)]=pending
        scores=[]
        for rank,(waiting,running,kv,inflight) in enumerate(loads):
            snapshot=snapshots[rank]
            unit=max(1.,snapshot["token_budget"]/max(1,snapshot["max_seqs"]))
            rows=snapshot["requests"]
            orphans=snapshot["orphan_requests"]
            pending_rows=pending_by_rank[rank]
            # Orphan snapshot currently has no context metadata. Retain upstream
            # token charge; never invent a prompt length or drop aborted work.
            outstanding=float(sum(orphans.values()))
            for key,row in rows.items():
                remaining=row["remaining"]
                pending=pending_rows.get(key)
                if row.get("admission_pending",False) and pending is not None:
                    remaining=min(remaining,pending.remaining)
                outstanding+=residual_work(row["prompt"],remaining)
            represented=len(rows)
            for key,pending in pending_rows.items():
                if key not in rows and key not in orphans:
                    # register stores initial total prompt as separate metadata;
                    # parent Pending.remaining continues ordinary lifecycle.
                    prompt=self._next_prompt_lengths.get(key,pending.remaining)
                    outstanding+=residual_work(prompt,pending.remaining)
                    represented+=1
            effective_count=max(represented,waiting+running,inflight)
            outstanding+=effective_count*unit
            outstanding+=waiting*6.*max(0.,max(kv,snapshot["kv"])-.5)*unit
            predicted=min(max(0,prompt_tokens-1),matches[rank])
            new_work=residual_work(prompt_tokens,max(1,prompt_tokens-predicted))
            scores.append(outstanding+new_work)
        chosen=min(range(count),key=lambda rank:(scores[rank],(rank-tie_start)%count))
        self.counts["context_weighted_routes"]+=1
        return chosen,matches[chosen],scores

    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self._next_prompt_lengths={}

    def register(self,request_id,rank,prompt_tokens,predicted_cached,keys,
                 event_writer=None,route_source="upstream"):
        existed=request_id in self.pending
        super().register(request_id,rank,prompt_tokens,predicted_cached,keys,
                         event_writer,route_source)
        if not existed and request_id in self.pending:
            self._next_prompt_lengths[request_key(request_id)]=prompt_tokens

    def finish(self,request_ids,event_writer=None):
        # Materialize once because the inherited loop consumes arbitrary iterables.
        request_ids=list(request_ids)
        super().finish(request_ids,event_writer)
        for req_id in request_ids:
            self._next_prompt_lengths.pop(request_key(req_id),None)

def verify_sources():
    manifest=json.loads((Path(__file__).parent/"manifest.json").read_text())
    for name,want in manifest["sources"].items():
        if hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()!=want:
            raise RuntimeError("Next routing source changed: "+name)
    for name,want in manifest["retained_sources"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=want:
            raise RuntimeError("Retained routing source changed: "+name)
    return manifest

def install_on(cls,reader_factory=None):
    # Existing pinned file and parent module class symbols are never changed.
    # Its lazy context() resolves parent.WorkloadRouter at first request, so wrap
    # installed route to initialize the next-router ahead of that context.
    if getattr(cls.get_core_engine_for_request,"_task4_workload",False):
        raise RuntimeError("Install next routing on a fresh unwrapped client")
    verify_sources()
    parent.install_on(cls,reader_factory)
    original_route=cls.get_core_engine_for_request
    def route(self,request):
        if getattr(self,"_task4_workload_router",None) is None:
            # Have original context allocate readers/writers safely, while
            # replacing only router class during serialized first initialization.
            # Avoid process-global class rebinding: prepare reader/writer exactly
            # as the inherited context expects, then let it reuse attributes.
            self._task4_workload_router=WorkloadRouter()
            directory=parent.configured_directory()
            self._task4_work_reader=(reader_factory() if reader_factory else
                parent.SnapshotReader(directory) if directory else None)
            self._task4_work_event_writer=parent.configured_writer()
        return original_route(self,request)
    route._task4_workload=True
    route._task4_context_weighted=True
    cls.get_core_engine_for_request=route

def install():
    if os.environ.get("TASK4_WORKLOAD_ROUTER")!="1":
        return
    from vllm.v1.engine.core_client import DPLBAsyncMPClient
    parent.verify_upstream()
    install_on(DPLBAsyncMPClient)
    print("[task4-workload-next] context-weighted residual placement installed",
          file=sys.stderr,flush=True)
