"""Actual CPU policy/scheduler and four-process committed-epoch quota gate."""
from pathlib import Path
from types import SimpleNamespace as S,ModuleType
from unittest.mock import patch
from collections import Counter
import ast,copy,contextlib,hashlib,io,itertools,json,multiprocessing as mp,os,random,sys,tempfile,time,fcntl
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent))
from c64_quota.policy import choose
from c64_quota.coordinator import QuotaCoordinator,verify_sources
from balanced_k4_20261115.policy import QuotaDecision,Snapshot,admission_quota
from balanced_k4_20261115 import coordinator as native
verify_sources()
def parent(states,rank,reason="wall_age_release",coordinated=True,allow=True,mask=None):
 mask=sum(1<<i for i,s in enumerate(states) if s.pending) if mask is None else mask
 q=admission_quota(states,rank) if allow and coordinated else -1 if allow else 0
 return QuotaDecision(allow,reason,-1,mask,123,coordinated,q)
cases=0;changed=0
for waits in itertools.product(range(4),repeat=4):
 states=tuple(Snapshot(0,16,w) for w in waits)
 for rank in range(4):
  baseline=parent(states,rank)
  control,detail=choose(baseline,states,rank,False)
  assert control is baseline and not detail["changed"]
  cand,detail=choose(baseline,states,rank,True)
  ready=[min(2,w) for w in waits]
  allowed=all(ready) and len(set(ready))>1
  assert cand.prefill_quota==(ready[rank] if allowed else baseline.prefill_quota)
  assert detail["eligible"]==allowed and cand.wait_ns==baseline.wait_ns
  assert cand.allow==baseline.allow and cand.reason==baseline.reason
  changed+=int(cand is not baseline);cases+=1
  for key,value in [("reason","all_ranks_ready"),("reason","prefill_only_rank"),
                    ("coordinated",False),("allow",False),("demand_mask",7),("prefill_quota",-1)]:
   kw=dict(allow=baseline.allow,reason=baseline.reason,pending_since=baseline.pending_since,
       demand_mask=baseline.demand_mask,wait_ns=baseline.wait_ns,coordinated=baseline.coordinated,
       prefill_quota=baseline.prefill_quota);kw[key]=value
   bad=QuotaDecision(**kw)
   assert choose(bad,states,rank,True)[0] is bad
   cases+=1
# Running prefill and a rank with no runnable decode must preserve original quota.
for states in [(Snapshot(1,15,2),*[Snapshot(0,16,1)]*3),
               (Snapshot(0,0,2),*[Snapshot(0,16,1)]*3)]:
 for rank in range(4):
  d=parent(states,rank);assert choose(d,states,rank,True)[0] is d;cases+=1
for args in [(parent([Snapshot(0,16,1)]*4,0),[Snapshot(0,16,1)]*3,0,True),
             (parent([Snapshot(0,16,1)]*4,0),[Snapshot(0,16,1)]*4,4,True),
             (parent([Snapshot(0,16,1)]*4,0),[Snapshot(0,16,1)]*4,0,1),
             (parent([Snapshot(0,16,1)]*4,0),[Snapshot(-1,16,1)]*4,0,True)]:
 try:choose(*args)
 except ValueError:pass
 else:raise AssertionError("invalid policy input accepted")

# Exact parent selected K4 source compiled using its actual native scheduler body.
V=Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm")
fixture=HERE.parent/"composition_prefill_20261114/verify_cpu.py"
head=fixture.read_text().split("\ncount=0;examples=[]",1)[0]
anchor='source=load("composition_source_cpu",HERE/"source.py")'
assert head.count(anchor)==1
head=head.replace(anchor,anchor+";source.V=Path("+repr(str(V))+")",1)
fns={"__file__":str(fixture),"__name__":"c64_quota_schedule_fixture"}
exec(compile(head,str(fixture),"exec"),fns)
from balanced_k4_20261115.source import compile_schedule
schedule=compile_schedule(fns["native"])
Req,Harness,Status=(fns[k] for k in ("Req","Harness","Status"))
def harness(decode,waiting,quota,streaming=0):
 h=Harness([Req("d"+str(i),131100,5) for i in range(decode)],
           [Req("w"+str(i),0,4096,Status.WAITING) for i in range(waiting)])
 h.max_num_scheduled_tokens=h.scheduler_config.max_num_batched_tokens=8576
 h.num_lookahead_tokens=h.num_spec_tokens=4
 h.vllm_config.speculative_config.max_num_new_slots_for_drafting=4
 h.num_waiting_for_streaming_input=streaming
 h._task3_phase_defer=False;h._task3_phase_last=QuotaDecision(True,"wall_age_release",-1,15,0,True,quota)
 h._task3_slot_stats=Counter();h._task3_whole_stats=Counter();h._task3_observe_whole=lambda*a:None
 return h
schedcases=0
for waits in itertools.product((1,2,3),repeat=4):
 states=[Snapshot(0,16,w) for w in waits]
 for rank in range(4):
  for enabled in (False,True):
   d=choose(parent(states,rank),states,rank,enabled)[0]
   for decode in (0,16,30,31,32):
    h=harness(decode,waits[rank],d.prefill_quota)
    y=schedule(h)
    assert y.total_num_scheduled_tokens+4*len(y.num_scheduled_tokens)<=8576
    assert len(h.running)<=32
    new=[rid for rid in y.num_scheduled_tokens if rid.startswith("w")]
    assert len(new)<=d.prefill_quota
    assert len(new)==min(d.prefill_quota,waits[rank],max(0,32-decode))
    assert all(y.num_scheduled_tokens[rid]==4096 for rid in new)
    assert len({rid for rid,_,_ in h.kv_cache_manager.calls})==len(h.kv_cache_manager.calls)
    touched={rid for rid,_,_ in h.kv_cache_manager.calls}
    assert all(r.request_id not in touched and r.num_computed_tokens==0 for r in h.waiting)
    for i in range(decode):assert y.num_scheduled_tokens["d"+str(i)]==5
    schedcases+=1

# Four actual processes/ranks use the same committed parent state under flock.
vectors=[(2,2,2,1),(1,2,1,2),(2,2,2,2),(1,0,2,1),(1,1,1,1)]
def worker(directory,rank,barrier,queue,enabled):
 try:
  os.environ["SYN_COHORT_MAX_WAIT_MS"]="30000"
  os.environ["SYN_C64_OWN_QUOTA"]="1" if enabled else "0"
  c=QuotaCoordinator(directory,rank,timeout_ms=200,policy="wall_cohort",max_wait_ms=10000)
  rows=[]
  for step,waits in enumerate(vectors):
   barrier.wait(10)
   if rank==0:
    fcntl.flock(c.fd,fcntl.LOCK_EX)
    try:
     native.HEADER.pack_into(c.mem,0,c.magic,4,native.RING,1,step-1,time.monotonic_ns()-31000000000)
    finally:fcntl.flock(c.fd,fcntl.LOCK_UN)
   barrier.wait(10)
   states=[Snapshot(0,16,w) for w in waits]
   d=c.exchange(1,step,states[rank])
   rows.append(dict(wave=1,step=step,quota=d.prefill_quota,reason=d.reason,
                    coordinated=d.coordinated,detail=c.last_release))
   barrier.wait(10)
  c.close();queue.put((rank,rows,None))
 except BaseException as e:queue.put((rank,[],repr(e)))

def multiprocess_gate(enabled):
 with tempfile.TemporaryDirectory(prefix="quota-ranks-",dir=HERE) as td:
  ctx=mp.get_context("fork");barrier=ctx.Barrier(4);queue=ctx.Queue()
  ps=[ctx.Process(target=worker,args=(td,r,barrier,queue,enabled)) for r in range(4)]
  for p in ps:p.start()
  result=[queue.get(timeout=25) for _ in ps]
  for p in ps:p.join(5);assert p.exitcode==0
  result.sort();assert not any(x[2] for x in result),result
  for step,waits in enumerate(vectors):
   states=[Snapshot(0,16,w) for w in waits]
   events=[rankrows[1][step] for rankrows in result]
   assert len({(d["reason"],d["coordinated"]) for d in events})==1
   for rank,d in enumerate(events):
    reference=parent(states,rank,reason=d["reason"])
    want=choose(reference,states,rank,enabled)[0]
    assert d["quota"]==want.prefill_quota,(enabled,step,rank,d,want)
    assert d["detail"]["states"]==[dict(prefill=0,decode=16,waiting=w) for w in waits]
  return len(vectors)*4

if __name__=="__main__":
 ranks=multiprocess_gate(False)+multiprocess_gate(True)
 with tempfile.TemporaryDirectory(prefix="quota-missing-",dir=HERE) as td,patch.dict(os.environ,{"SYN_COHORT_MAX_WAIT_MS":"30000","SYN_C64_OWN_QUOTA":"1"}):
  c=QuotaCoordinator(td,0,timeout_ms=2,policy="wall_cohort",max_wait_ms=10000)
  d=c.exchange(0,0,Snapshot(0,16,2))
  assert d.allow and not d.coordinated and d.prefill_quota==-1 and c.last_release is None
  c.close()
  c=QuotaCoordinator(td,1,timeout_ms=2,policy="wall_cohort",max_wait_ms=10000)
  d=c.exchange(0,0,Snapshot(0,16,1))
  assert d.allow and not d.coordinated and d.prefill_quota==-1 and c.last_release is None
  c.close()
 for value in ("-1","2","yes"):
  with tempfile.TemporaryDirectory(dir=HERE) as td,patch.dict(os.environ,{"SYN_C64_OWN_QUOTA":value,"SYN_COHORT_MAX_WAIT_MS":"30000"}):
   try:c=QuotaCoordinator(td,0,policy="wall_cohort",max_wait_ms=10000)
   except ValueError:pass
   else:raise AssertionError("invalid flag accepted")
 original=json.loads((ROOT/"records/original-source-manifest.json").read_text())["files"]
 for row in original:assert hashlib.sha256((ROOT/row["file"]).read_bytes()).hexdigest()==row["sha256"]
 out=dict(passed=True,CPU_only=True,GPU_used=False,policy_cases=cases,
          changed_policy_rank_cases=changed,actual_native_schedule_cases=schedcases,
          actual_four_process_rank_epochs=ranks,missing_and_late_peer_native_fallback=True,
          unique_KV_admission=True,budget8576_seq32_preserved=True,
          original_source_files_unchanged=len(original),
          source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")})
 with (HERE/"cpu-evidence.json").open("x") as f:json.dump(out,f,indent=2)
 print(json.dumps(out,indent=2))
