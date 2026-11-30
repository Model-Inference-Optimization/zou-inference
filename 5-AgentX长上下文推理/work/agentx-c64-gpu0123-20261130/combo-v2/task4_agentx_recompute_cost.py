"""Bounded new-recompute cost routing; CPU-prepared, no GPU qualification.

Same token fingerprints, parent pending/accounting/overload fallback and native
KV lookup. Adds no cache, output or runner manipulation. Explicit install only.
"""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from task4_workload_router import routing

PARENT_SHA='6a3a8b32ad5387db25919e7e12ae4386d460ac335c196fef0a0820ec110e46d2'
PARENT=routing.WorkloadRouter
_INSTALLED=False
DEFAULTS={'new_work_weight':2.0,'minimum_prefix':32768,'minimum_saving':16384,
          'maximum_extra_score':65536,'maximum_waiting':4,'maximum_kv':0.80}


def choose_candidate(baseline,matches,scores,prompt_tokens,loads,snapshots,pending,request_key,tie_start=0,**options):
    """Pure selection function. Parent supplied scores remain unmodified."""
    policy={**DEFAULTS,**options};weight=policy['new_work_weight']
    if not math.isfinite(weight) or not 1<=weight<=4:raise ValueError('Use new-work weight in [1,4]')
    if not (len(matches)==len(scores)==len(loads)==len(snapshots)):raise ValueError('Rank geometry differs')
    selected,depth=baseline
    if weight==1 or prompt_tokens<=policy['minimum_prefix']:return selected,depth,None
    predicted=[min(max(0,prompt_tokens-1),max(0,int(hit))) for hit in matches]
    # Equivalent to queue + beta*newwork; inherited queue model and exactly
    # one unit of old credit are already included in the parent score.
    cost=[score+(weight-1)*max(1,prompt_tokens-hit) for score,hit in zip(scores,predicted)]
    candidates=[selected]
    pending_keys=[set() for _ in loads]
    for rid,item in pending.items():
        if 0<=item.rank<len(loads):pending_keys[item.rank].add(request_key(rid))
    for rank,(waiting,running,kv,inflight) in enumerate(loads):
        if rank==selected:continue
        snapshot=snapshots[rank]
        represented=set(snapshot['requests'])|set(snapshot['orphan_requests'])|pending_keys[rank]
        active=max(len(represented),waiting+running,inflight)
        saving=predicted[rank]-predicted[selected]
        if (predicted[rank]<policy['minimum_prefix'] or saving<policy['minimum_saving'] or
            waiting>policy['maximum_waiting'] or active>=snapshot['max_seqs'] or
            max(kv,snapshot['kv'])>=policy['maximum_kv'] or
            scores[rank]-scores[selected]>policy['maximum_extra_score']):continue
        candidates.append(rank)
    rank=min(candidates,key=lambda r:(cost[r],(r-tie_start)%len(loads)))
    if rank==selected:return selected,depth,None
    return rank,predicted[rank],{'from_rank':selected,'to_rank':rank,'new_work_weight':weight,
        'estimated_new_recompute_before':max(1,prompt_tokens-predicted[selected]),
        'estimated_new_recompute_after':max(1,prompt_tokens-predicted[rank]),
        'extra_parent_score':scores[rank]-scores[selected],
        'weighted_cost_before':cost[selected],'weighted_cost_after':cost[rank],
        'alternate_residency_proven':False}


class RecomputeCostRouter(PARENT):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.new_work_weight=float(os.environ.get('TASK4_AGENTX_NEW_WORK_WEIGHT','2'))
        if self.new_work_weight not in (1.,2.,4.):raise ValueError('Review only weight1/2/4')
        self._cost_decision=None
    def choose_work(self,keys,prompt_tokens,loads,snapshots,tie_start=0,now=None):
        selected,depth,scores=super().choose_work(keys,prompt_tokens,loads,snapshots,tie_start,now)
        matches=self.matches(keys,len(loads),now)
        rank,hit,self._cost_decision=choose_candidate((selected,depth),matches,scores,prompt_tokens,
            loads,snapshots,self.pending,routing.request_key,tie_start,new_work_weight=self.new_work_weight)
        if rank!=selected:self.counts['recompute_cost_overrides']+=1
        return rank,hit,scores
    def register(self,request_id,rank,prompt_tokens,predicted_cached,keys,event_writer=None,route_source='upstream'):
        decision,self._cost_decision=self._cost_decision,None
        is_new=request_id not in self.pending
        super().register(request_id,rank,prompt_tokens,predicted_cached,keys,event_writer,route_source)
        if is_new and decision:
            # Parent RequestEventWriter has an exact event/field contract.
            # Keep native route/prefill/finish events unchanged; this separate
            # scalar diagnostic cannot turn an admitted request into an error.
            try:
                print('[task4-agentx-recompute-decision] '+json.dumps({
                    'request':routing.request_key(request_id),**decision},sort_keys=True),
                    file=sys.stderr,flush=True)
            except OSError:
                self.counts['recompute_diagnostic_write_errors']+=1


def install(*,startup_state=None):
    """Select the new class before any client is constructed; do not rewrap route."""
    global _INSTALLED
    if os.environ.get('TASK4_AGENTX_RECOMPUTE_COST')!='1':raise RuntimeError('Explicit opt-in required')
    if _INSTALLED:raise RuntimeError('Cost router already installed; duplicate startup refused')
    if startup_state!={'original_bootstrap_complete':True,'before_cli_main':True}:
        raise RuntimeError('Install only from the pinned fresh startup hook before CLI main')
    source=Path(sys.modules[PARENT.__module__].__file__).resolve()
    if sha256(source.read_bytes()).hexdigest()!=PARENT_SHA or routing.WorkloadRouter is not PARENT:
        raise RuntimeError('Exact original router required; do not stack affinity/recent-prefix overrides')
    from vllm.v1.engine.core_client import DPLBAsyncMPClient
    original_wrapper=DPLBAsyncMPClient.get_core_engine_for_request
    if (not getattr(original_wrapper,'_task4_workload',False) or
            original_wrapper.__globals__ is not routing.__dict__):
        raise RuntimeError('Pinned original workload wrapper must already be installed')
    # The pinned original wrapper context() resolves WorkloadRouter from its
    # module globals only when the first request is routed. Select that target
    # now, before CLI main creates clients. Calling routing.install() again
    # would hit its sentinel; no second native wrapper is necessary or added.
    routing.WorkloadRouter=RecomputeCostRouter
    if DPLBAsyncMPClient.get_core_engine_for_request is not original_wrapper:
        raise RuntimeError('Unexpected duplicate native route wrapper')
    _INSTALLED=True
    print('[task4-agentx-recompute-cost] '+json.dumps({**DEFAULTS,'new_work_weight':float(os.environ.get('TASK4_AGENTX_NEW_WORK_WEIGHT','4')),'installed':True,
        'wrapper_reused':True,'late_context_class':RecomputeCostRouter.__name__}),file=sys.stderr,flush=True)
