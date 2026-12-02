"""Import actual wrapper and execute inherited native schedule plus observer."""
from pathlib import Path
from types import SimpleNamespace as S,ModuleType
from collections import Counter
from unittest.mock import patch
import sys,json,hashlib,contextlib,io
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
# Reuse the passing gate's real native scheduler/fixture, without its writing tail.
ns={"__file__":str(HERE/"verify_cpu.py"),"__name__":"quota_fixture"}
exec(compile((HERE/"verify_cpu.py").read_text().split('\nif __name__=="__main__":',1)[0],
             str(HERE/"verify_cpu.py"),"exec"),ns)
Harness=ns["Harness"]
class Scheduler:
    schedule=ns["fns"]["native"]
class AsyncScheduler(Harness):
    pass
a=ModuleType("vllm.v1.core.sched.scheduler");a.Scheduler=Scheduler
b=ModuleType("vllm.v1.core.sched.async_scheduler");b.AsyncScheduler=AsyncScheduler
with patch.dict(sys.modules,{"vllm.v1.core.sched.scheduler":a,"vllm.v1.core.sched.async_scheduler":b}):
    from c64_quota.scheduler import QuotaScheduler
def make(d,w,q,event):
    h=ns["harness"](d,w,q)
    h.vllm_config.parallel_config=S(data_parallel_rank=0)
    x=QuotaScheduler.__new__(QuotaScheduler);x.__dict__.update(h.__dict__)
    # Use actual class observer, not harness's inert fixture hook.
    del x.__dict__["_task3_observe_whole"]
    x._task3_phase_client=S(last_release=event)
    x._c64_quota_events=x._c64_quota_dropped=0;x._c64_quota_limit=2
    return x
event=dict(wave=2,step=100,rank=0,mode="control",reason="wall_age_release",
 demand_mask=15,coordinated=True,states=[dict(prefill=0,decode=16,waiting=w) for w in [2,2,2,1]],
 ready=[2,2,2,1],eligible=True,changed=False,parent_quota=1,quota=1)
def kv_calls(h):
    def clean(v):
        return {"block_ids":v.get_block_ids()} if hasattr(v,"get_block_ids") else v
    return [(rid,tokens,{k:clean(v) for k,v in kw.items()}) for rid,tokens,kw in h.kv_cache_manager.calls]
cases=0;rows=[]
for d in (0,16,31,32):
 for w in (1,2,3):
  for q in (1,2):
   x=make(d,w,q,event)
   reference=ns["harness"](d,w,q)
   want=ns["schedule"](reference)
   log=io.StringIO()
   with contextlib.redirect_stderr(log):y=x.schedule()
   assert y.num_scheduled_tokens==want.num_scheduled_tokens
   assert kv_calls(x)==kv_calls(reference)
   assert x.current_step==reference.current_step
   lines=[json.loads(line.split(" ",1)[1]) for line in log.getvalue().splitlines()
          if line.startswith("[syn-c64-quota] ")]
   assert len(lines)==1
   row=lines[0]
   assert row["wave"]==2 and row["step"]==100 and row["rank"]==0
   assert row["ready"]==[2,2,2,1] and row["parent_quota"]==1 and row["quota"]==1
   admitted=sum(rid.startswith("w") for rid in y.num_scheduled_tokens)
   assert row["new_prefills"]==admitted
   assert row["scheduled_prefill_requests"]==admitted
   assert row["scheduled_prefill_rows"]==admitted*4096
   assert row["scheduled_decode_requests"]==d and row["scheduled_decode_rows"]==d*5
   assert row["scheduler_step"]==x.current_step and row["schedule_cpu_us"]>=0
   assert x._task3_whole_stats["steps"]==1
   rows.append(row);cases+=1
# Official input token count4100: preserve parent chunking and reservation exactly.
official_cases=0
for d in (0,16,30,31,32):
 for w in (1,2,3):
  for q in (1,2):
   x=make(d,w,q,event);reference=ns["harness"](d,w,q)
   for h in (x,reference):
    h._get_local_prefix_cache_hit=lambda r,*a:(ns["fns"]["Blocks"](),126972,0,False)
    for req in h.waiting:
     req.num_prompt_tokens=131072
   log=io.StringIO()
   with contextlib.redirect_stderr(log):y=x.schedule()
   want=ns["schedule"](reference)
   assert y.num_scheduled_tokens==want.num_scheduled_tokens
   assert kv_calls(x)==kv_calls(reference)
   assert y.total_num_scheduled_tokens+4*len(y.num_scheduled_tokens)<=8576
   assert len(x.running)<=32
   new=[rid for rid in y.num_scheduled_tokens if rid.startswith("w")]
   assert len(new)<=q
   assert all(0<y.num_scheduled_tokens[rid]<=4100 for rid in new)
   touched={rid for rid,_,_ in x.kv_cache_manager.calls}
   assert all(req.request_id not in touched and req.num_computed_tokens==0 for req in x.waiting)
   row=next(json.loads(line.split(" ",1)[1]) for line in log.getvalue().splitlines()
            if line.startswith("[syn-c64-quota] "))
   assert row["new_prefills"]==len(new)
   assert row["scheduled_prefill_rows"]==sum(y.num_scheduled_tokens[rid] for rid in new)
   official_cases+=1
# Eventless pure-decode step is silent. Eventless prefill still records actual work.
for w,expected in [(0,0),(1,1)]:
 x=make(16,w,1,None);log=io.StringIO()
 with contextlib.redirect_stderr(log):x.schedule()
 lines=[line for line in log.getvalue().splitlines() if line.startswith("[syn-c64-quota] ")]
 assert len(lines)==expected
 if expected:assert not json.loads(lines[0].split(" ",1)[1])["observed_release"]
# Bounded logging preserves native work/stats after cap; exact2 emitted,3 dropped.
x=make(16,0,1,event);log=io.StringIO()
with contextlib.redirect_stderr(log):
 for _ in range(5):x.schedule()
assert sum(line.startswith("[syn-c64-quota] ") for line in log.getvalue().splitlines())==2
assert x._c64_quota_events==2 and x._c64_quota_dropped==3
assert x._task3_whole_stats["steps"]==5
# Import leaves coordinator binding exact; no native package mutation or CUDA init.
from balanced_k4_20261115 import base_scheduler
from c64_quota.coordinator import QuotaCoordinator
assert base_scheduler.SharedCoordinator is QuotaCoordinator
import torch
assert not torch.cuda.is_initialized()
original=json.loads((ROOT/"records/original-source-manifest.json").read_text())["files"]
for row in original:assert hashlib.sha256((ROOT/row["file"]).read_bytes()).hexdigest()==row["sha256"]
out=dict(passed=True,CPU_only=True,cuda_initialized=False,actual_wrapper_schedule_cases=cases,official4100_schedule_cases=official_cases,
 actual_current_step_field_confirmed=True,observer_executes_parent=True,
 native_KV_calls_and_output_identical=True,new_prefills_counter_observed=True,
 eventless_decode_silent=True,eventless_prefill_logged=True,bounded_event_log=True,
 original_source_files_unchanged=len(original),
 example=rows[8],source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")})
with (HERE/"cpu-scheduler-evidence.json").open("x") as f:json.dump(out,f,indent=2)
print(json.dumps(out,indent=2))
