"""CPU-only local scheduler policy. No device, cache or request mutation."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass,field

ALIGN=256
MIN_PREFILL=1024
MAX_CHUNK=4096
AGE_BOOST_STEPS=4

@dataclass
class StepPlan:
    enabled: bool
    reason: str
    token_budget: int
    prefill_budget: int
    decode_requests: int
    prefill_requests: int
    waiting_requests: int
    reserved_short_rows: int
    spent: int=0
    charges: dict=field(default_factory=dict)

    @property
    def remaining(self):
        return max(0,self.prefill_budget-self.spent)

    def limit(self,request,computed,proposed):
        # One-to-four-row extends are decode-compatible and need no prefill cap.
        if not self.enabled or request.num_prompt_tokens-computed<=4 or proposed<=4:
            return proposed
        allowed=min(proposed,self.remaining,MAX_CHUNK)
        # End nonfinal chunks at a cache block boundary when a boundary fits.
        if allowed < request.num_prompt_tokens-computed:
            aligned=(computed+allowed)//ALIGN*ALIGN-computed
            if aligned>0:allowed=aligned
        return allowed

    def commit(self,request,computed,tokens):
        if not self.enabled or request.num_prompt_tokens-computed<=4 or tokens<=4:return
        if request.request_id in self.charges:raise RuntimeError("Request scheduled twice")
        self.charges[request.request_id]=tokens
        self.spent+=tokens
        if self.spent>self.prefill_budget:raise RuntimeError("Prefill quota exceeded")

    def release(self,request_id):
        self.spent-=self.charges.pop(request_id,0)

class PrefillPlanner:
    def __init__(self):
        self.first_seen={}
        self.counts=Counter()
        self.steps=0
        self.prefill_rows=0
        self.short_rows=0

    def plan(self,scheduler):
        step=scheduler.current_step
        running=scheduler.running
        p=[r for r in running if r.num_prompt_tokens-r.num_computed_tokens>4]
        d=[r for r in running if r.num_prompt_tokens-r.num_computed_tokens<=4]
        live={r.request_id for r in p}
        self.first_seen={rid:age for rid,age in self.first_seen.items() if rid in live}
        for r in p:self.first_seen.setdefault(r.request_id,step)
        _,waiting=scheduler.get_request_counts()
        active=len(running)
        slots=max(0,scheduler.max_num_active_reqs-active)
        admissible=min(scheduler.max_num_running_reqs-len(d),len(p)+min(waiting,slots))
        maximum=scheduler.max_num_scheduled_tokens
        reason="pure_decode" if not p and not waiting else "prefill_without_active_decode"
        if not d or admissible<=0:
            return StepPlan(False,reason,maximum,maximum,len(d),len(p),waiting,0)
        # Preserve all short queries and native speculative input lookahead.
        # Counts include potential admissions, so later decode-like cache hits
        # cannot consume capacity reserved for existing running decodes.
        max_reqs=min(scheduler.max_num_running_reqs,active+min(waiting,slots))
        short_reserve=4*max_reqs
        spec=scheduler.vllm_config.speculative_config
        draft_slots=spec.max_num_new_slots_for_drafting if spec is not None else 0
        physical=min(maximum,scheduler.scheduler_config.max_num_batched_tokens-max_reqs*draft_slots)
        available=max(0,physical-short_reserve)
        raw=maximum*admissible//max(1,len(d)+admissible)
        pool=max(MIN_PREFILL,raw//ALIGN*ALIGN)
        reason="composition_share"
        # When the global-local backlog has only one/two prefills left, finish
        # them promptly instead of stretching last-TTFT behind many decodes.
        pending=len(p)+waiting
        if pending<=2:
            pool=max(pool,MAX_CHUNK*pending)
            reason="drain_last_prefills"
        elif p and max(step-self.first_seen[r.request_id] for r in p)>=AGE_BOOST_STEPS:
            pool=max(pool,MAX_CHUNK)
            reason="aged_chunk_boost"
        pool=min(pool,available)
        if pool<=0:
            return StepPlan(False,"no_room_for_bounded_prefill",maximum,maximum,len(d),len(p),waiting,0)
        return StepPlan(True,reason,min(maximum,pool+short_reserve),
                        pool,len(d),len(p),waiting,short_reserve)

    def observe(self,plan,output):
        self.steps+=1
        self.counts[plan.reason]+=1
        self.prefill_rows+=plan.spent
        self.short_rows+=output.total_num_scheduled_tokens-plan.spent
        return {"steps":self.steps,"reasons":dict(self.counts),
                "capped_prefill_rows":self.prefill_rows,
                "other_scheduled_rows":self.short_rows}
