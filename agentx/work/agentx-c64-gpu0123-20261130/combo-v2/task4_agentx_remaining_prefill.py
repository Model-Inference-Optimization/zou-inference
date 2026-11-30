"""Same6144 quota with bounded progress and shortest remaining prefill first."""
from hashlib import sha256
import inspect
from pathlib import Path
from types import FunctionType

from task4_agentx_shared_prefill_6144 import (
    CadenceObservedScheduler,_SharedPrefill6144Core,with_prefill_budget,
)
from task4_agentx_shared_prefill_admission import account,make_shared_prefill_admission_schedule
from task4_agentx_remaining_prefill_policy import plan

NATIVE_SHA='7dada16d9fe3e72a00da95dd4949c3b705d47b58056077fa0defd582ea593a45'
PARENT_PINS={
 'task4_agentx_decode_prefill_budget':'98889d8c47db9910d41cf5560cbe7ff14faf7fdb4e65ce9dbf5e3b573374c329',
 'task4_agentx_aggregate_prefill':'e9ff28069d2fd408fdf3a6a24bc9dafc803842dbf0acf7afee8ca147a7e4f5da',
 'task4_agentx_decode_prefill_cadence_guard':'c8dc4c73729f6df76cee77621ff99d8309ce98981ff337b8ec71cc45f762eb4d',
 'task4_short_prefill.scheduler':'2844697259d5e9ee7fef8e0cacc418d0cc81443cc6107ee15a498c36a09c2cbb',
 'task4_short_prefill_accounting.scheduler':'ad637888dd2caf3cd3e1c798d27c7d86f78b96fd9c2b856fee2632cce816ca8a',
 'task4_agentx_cadence_observer':'971dbe771f6c5fabaed4770636d4a2b62329628ebe9ba66cfbc2251a1e365972',
 'task4_agentx_ready_kv_prefill':'8e8a158e6322d616fa9cb4afba4feb6b670811c32e491785e4e0eff6d222fee1',
 'task4_agentx_shared_running_prefill':'959df9bca1c4ce385a5f571294e1d25beb61ef0dc4d5dfd36d44dc627a0594a4',
 'task4_agentx_shared_prefill_admission':'915f865d6e4672b57e8c76471e73439c2298ffa555b6e8fd9aa80ca81a1e4d59',
 'task4_agentx_shared_prefill_6144':'83817f23857991b9d5581369ed81bd51207b3f0487fca2c73a2997588d3d2b5c',
}


def remaining_plan(scheduler,scheduled,ordinary,token_budget,input_budget,draft_slots,threshold):
    native=account.base.native
    if (ordinary is None or scheduler.policy!=native.SchedulingPolicy.FCFS
        or scheduler.need_mamba_block_aligned_split or scheduler.ec_connector is not None
        or scheduler.aux_output_connector is not None or scheduler.lora_config is not None):
        return None
    rows=[]
    for r in scheduler.running:
        if not r.is_prefill_chunk or r.request_id in scheduled:continue
        if (r.has_encoder_inputs or r.resumable or r.num_stale_output_tokens
            or r.use_structured_output):return None
        if scheduler.current_step<r.next_decode_eligible_step:continue
        if (r.num_output_placeholders>0 and r.num_computed_tokens+2-r.num_output_placeholders
            >=r.num_prompt_tokens+r.max_tokens):continue
        remaining=r.num_tokens_with_spec+r.num_output_placeholders-r.num_computed_tokens
        remaining=min(remaining,scheduler.max_model_len-r.num_computed_tokens-scheduler.num_sampled_tokens_per_step)
        if remaining>0:rows.append((r.request_id,remaining,r.arrival_time))
    history=getattr(scheduler,'_remaining_prefill_last_progress',{})
    history={rid:step for rid,step in history.items()if rid in scheduler.requests}
    for rid,_,_ in rows:history.setdefault(rid,scheduler.current_step)
    scheduler._remaining_prefill_last_progress=history
    budget=min(ordinary,token_budget)
    order,quotas,info=plan(rows,budget,threshold,scheduler.current_step,history,account.time.time(),draft_slots,
                         input_budget=input_budget,lookahead=scheduler.num_prefill_lookahead)
    scheduler._cadence_counts['remaining_plan_steps']+=1
    scheduler._cadence_counts['remaining_plan_aged_lead']+=int(info.get('aged_lead',False))
    scheduler._cadence_counts['remaining_plan_minima_unserved']+=info.get('unscheduled_minima',0)
    scheduler._cadence_counts['remaining_plan_tokens']+=sum(quotas.values())
    return order,quotas


def make_remaining_schedule(ready=False):
    native=account.base.native
    if sha256(Path(inspect.getsourcefile(native.Scheduler)).read_bytes()).hexdigest()!=NATIVE_SHA:
        raise RuntimeError('Native scheduler drift')
    import importlib
    for name,digest in PARENT_PINS.items():
        module=importlib.import_module(name)
        if sha256(Path(module.__file__).read_bytes()).hexdigest()!=digest:raise RuntimeError('Parent source drift '+name)
    replace=account.base.replace_once
    def compile_remaining(source,filename,mode):
        source=replace(source,
            '        remaining_prefills = set()\n',
            '        remaining_prefills = set()\n'
            '        remaining_quota = None\n')
        source=replace(source,'        req_index = 0\n',
            '        if phase == "remaining":\n'
            '            planned = remaining_plan(self, num_scheduled_tokens, ordinary_prefill_remaining, token_budget, input_budget, draft_slots, long_prefill_token_threshold)\n'
            '            if planned is not None:\n'
            '                order, remaining_quota = planned\n'
            '        req_index = 0\n')
        source=replace(source,
            '                num_new_tokens = min(num_new_tokens, ordinary_prefill_remaining, share)\n',
            '                if remaining_quota is not None:\n'
            '                    share = remaining_quota.get(request.request_id, 0)\n'
            '                num_new_tokens = min(num_new_tokens, ordinary_prefill_remaining, share)\n')
        source=replace(source,
            '            if ordinary_prefill_remaining is not None and request.is_prefill_chunk:\n'
            '                ordinary_prefill_remaining -= num_new_tokens\n',
            '            if ordinary_prefill_remaining is not None and request.is_prefill_chunk:\n'
            '                ordinary_prefill_remaining -= num_new_tokens\n'
            '                if remaining_quota is not None:\n'
            '                    self._remaining_prefill_last_progress[request_id] = self.current_step\n'
            '                    self._cadence_counts["remaining_actual_tokens"] += num_new_tokens\n')
        return compile(source,filename,mode)
    if ready:
        from task4_agentx_ready_kv_prefill import make_ready_kv_schedule
        parent=make_ready_kv_schedule
    else:parent=make_shared_prefill_admission_schedule
    builder=FunctionType(parent.__code__,dict(parent.__globals__,compile=compile_remaining))
    return with_prefill_budget(builder(),remaining_plan=remaining_plan)


_schedule_remaining=make_remaining_schedule()
_schedule_remaining_ready=make_remaining_schedule(ready=True)


class _RemainingPrefillCore(_SharedPrefill6144Core):
    schedule=with_prefill_budget(_SharedPrefill6144Core.schedule,_schedule_mixed=_schedule_remaining)


class RemainingPrefillScheduler(CadenceObservedScheduler,_RemainingPrefillCore):
    """Decode/short admission unchanged; concentrate only eligible running-prefill work."""


class _RemainingReadyKVCore(_SharedPrefill6144Core):
    schedule=with_prefill_budget(_SharedPrefill6144Core.schedule,_schedule_mixed=_schedule_remaining_ready)


class RemainingReadyKVPrefillScheduler(CadenceObservedScheduler,_RemainingReadyKVCore):
    """Ready-KV admission then bounded remaining-first grants in the same6144budget."""
