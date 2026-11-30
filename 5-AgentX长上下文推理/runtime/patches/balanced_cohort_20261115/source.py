"""Change admission before allocation; never truncate committed outputs."""
from pathlib import Path
import __future__,functools
from whole_prefill_20261115 import source as base
from phase_coord_20261114.source import NEW as BASE_DEFER
HERE=Path(__file__).resolve().parent
NEW_DEFER="""    _task3_decision = getattr(self, "_task3_phase_last", None)
    _task3_coordinated = bool(_task3_decision is not None and _task3_decision.coordinated)
    _task3_quota = getattr(_task3_decision, "prefill_quota", -1) if _task3_coordinated else -1
    _task3_new_prefills = 0
    defer_prefills = (
        self._task3_phase_defer if _task3_coordinated
        else (throttle_prefills and not self.prefill_capacity_bound)
    ) and any(not r.is_prefill_chunk for r in self.running)
    if _task3_coordinated and not self._task3_phase_defer and throttle_prefills:
        self._task3_slot_stats["coordinated_cadence_override"] += 1
"""
ADMIT_ANCHOR="""            else:
                request_token_budget = min(token_budget, input_budget - draft_slots)
"""
ADMIT_NEW="""            elif (_task3_quota >= 0 and _task3_new_prefills >= _task3_quota
                    and request.num_prompt_tokens - num_computed_tokens > 4):
                self._task3_slot_stats["quota_deferred"] += 1
                break
            else:
                request_token_budget = min(token_budget, input_budget - draft_slots)
"""
COMMIT_ANCHOR="""            request = request_queue.pop_request()
            self.deferred_waiting.discard(request)
            self.running.append(request)
"""
COMMIT_NEW="""            if request.num_prompt_tokens - num_computed_tokens > 4:
                _task3_new_prefills += 1
                self._task3_slot_stats["new_prefills"] += 1
            request = request_queue.pop_request()
            self.deferred_waiting.discard(request)
            self.running.append(request)
"""
def transformed():
    text,original=base.transformed()
    for a,b in [(BASE_DEFER,NEW_DEFER),(ADMIT_ANCHOR,ADMIT_NEW),(COMMIT_ANCHOR,COMMIT_NEW)]:
        if text.count(a)!=1:raise RuntimeError("slot scheduler source anchor drift: "+repr(a))
        text=text.replace(a,b,1)
    return text,original
def compile_schedule(original):
    text,_=transformed();scope={}
    exec(compile(text,str(HERE/"source.py")+":schedule","exec",
                 flags=__future__.annotations.compiler_flag,dont_inherit=True),
         original.__globals__,scope)
    return functools.update_wrapper(scope["schedule"],original)
