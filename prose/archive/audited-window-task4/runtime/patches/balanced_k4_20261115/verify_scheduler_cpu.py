"""CPU verification of real pinned schedule and multiprocess rendezvous."""
from pathlib import Path
from collections import Counter
import json,sys,tempfile,multiprocessing as mp,random,difflib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from balanced_k4_20261115 import source
from balanced_k4_20261115.policy import QuotaDecision,Snapshot,admissible_snapshot,choose_cohort,admission_quota
from balanced_k4_20261115.coordinator import BalancedCohortCoordinator
fixture=HERE.parent/"composition_prefill_20261114/verify_cpu.py"
head=fixture.read_text().split("\ncount=0;examples=[]",1)[0]
ns={"__file__":str(fixture),"__name__":"slot_cpu_fixtures"}
exec(compile(head,str(fixture),"exec"),ns)
Req,Harness,Status=(ns[k] for k in ("Req","Harness","Status"))
candidate=source.compile_schedule(ns["native"])

def make(d,p,w,q,allow=True,coordinated=True,streaming=0,query=4096):
    h=Harness([Req("d"+str(i),131100,5) for i in range(d)]+
              [Req("p"+str(i),131072-query,query) for i in range(p)],
              [Req("w"+str(i),0,4096,Status.WAITING) for i in range(w)])
    h.max_num_scheduled_tokens=h.scheduler_config.max_num_batched_tokens=8576
    h.num_lookahead_tokens=h.num_spec_tokens=4
    h.vllm_config.speculative_config.max_num_new_slots_for_drafting=4
    h.num_waiting_for_streaming_input=streaming
    h._task3_phase_defer=not allow
    h._task3_phase_last=QuotaDecision(allow,"all_ranks_ready",-1,15,0,coordinated,q)
    h._task3_slot_stats=Counter();h._task3_whole_stats=Counter()
    h._task3_observe_whole=lambda *a:None
    return h

def check(h,y,d):
    assert y.total_num_scheduled_tokens<=8576
    assert sum(y.num_scheduled_tokens.values())+4*len(y.num_scheduled_tokens)<=8576
    assert len(h.running)+h.num_waiting_for_streaming_input<=32
    for i in range(d):
        assert y.num_scheduled_tokens.get("d"+str(i))==5
        assert y.scheduled_spec_decode_tokens["d"+str(i)]==[0,1,2,3]
    assert all(n==4096 for rid,n in y.num_scheduled_tokens.items() if rid.startswith("w"))
    assert all(n==126976 for rid,n in h.kv_cache_manager.hits)
    assert all(r.num_in_flight_tokens==y.num_scheduled_tokens[r.request_id]
               for r in h.running if r.request_id in y.num_scheduled_tokens)
    # Deferred requests never reserve KV or mutate their computed count.
    touched={x[0] for x in h.kv_cache_manager.calls}
    assert all(r.request_id not in touched and r.num_computed_tokens==0 for r in h.waiting)

cases=0
for d in (0,1,8,24,28,30,31,32):
 for w in (0,1,2,4,32):
  for q in (-1,0,1,2):
   for throttle in (False,True):
    for coordinated in (False,True):
     for streaming in (0,min(2,32-d)):
      h=make(d,0,w,q,coordinated=coordinated,streaming=streaming)
      y=candidate(h,throttle);check(h,y,d)
      nw=sum(r.startswith("w") for r in y.num_scheduled_tokens)
      if coordinated and q>=0:assert nw<=q
      if not coordinated and throttle and d:assert nw==0
      if coordinated and q>0 and w and d+streaming<32:
       assert nw==min(q,w,32-d-streaming,2),(d,w,q,throttle,y.num_scheduled_tokens)
      cases+=1
# Already running prefills progress even when admission quota is zero.
for d in (0,8,30):
 h=make(d,1,4,0);y=candidate(h,True);check(h,y,d)
 assert y.num_scheduled_tokens["p0"]==4096
 assert not any(k.startswith("w") for k in y.num_scheduled_tokens)
# Native fallback is actual native cadence behavior, not stale defer.
h=make(8,0,4,0,allow=False,coordinated=False)
assert sum(k.startswith("w") for k in candidate(h,False).num_scheduled_tokens)==2
h=make(8,1,4,2);h._pause_state=ns["Pause"].PAUSED_ALL
assert candidate(h,False).total_num_scheduled_tokens==0
h=make(8,0,4,2);h._pause_state=ns["Pause"].PAUSED_NEW
assert all(k.startswith("d") for k in candidate(h,False).num_scheduled_tokens)
h=make(0,0,4,1);h.kv_cache_manager.fail_on.add("w0")
assert candidate(h,False).total_num_scheduled_tokens==0
for query in (1,4,5,1024,4095,4096,4097,126976):
 h=make(0,1,0,-1,query=query);y=candidate(h)
 assert 0<y.total_num_scheduled_tokens<=8576
 if 5<query<=4096:assert y.num_scheduled_tokens["p0"]==query

rng=random.Random(731);policy_cases=0;t=10_000_000_000
for _ in range(10000):
 states=[]
 for r in range(4):
  n=rng.randrange(33);p=rng.randrange(min(n,2)+1);stream=rng.randrange(33-n)
  w=rng.randrange(40);s=admissible_snapshot(p,n-p,w,stream)
  assert s.waiting<=max(0,32-n-stream) and s.waiting<=w
  states.append(s)
 d=choose_cohort(states,1,t,5_000_000_000,t+5_000_000_000)
 if any(s.pending for s in states):assert d.allow
 qs=[admission_quota(states,r) for r in range(4)]
 if not any(s.prefill or s.prefill_only for s in states):
  pos=[n for n in qs if n>0];assert not pos or min(pos)==max(pos)
  assert all(qs[r]<=min(2,states[r].waiting) for r in range(4))
 policy_cases+=1

# Capacity-ready cohorts versus the prior single-suffix release regression.
D0=Snapshot(0,32,0); Q1=Snapshot(0,31,1); Q2=Snapshot(0,30,2)
assert not choose_cohort([Q1]*4,1,now_ns=t).allow
assert choose_cohort([Q2]*4,1,now_ns=t).allow
assert not choose_cohort([Q2,Q1,Q2,Q1],1,now_ns=t).allow
assert choose_cohort([Q2,Q1,Q2,Q1],2,t,5_000_000_000,t+5_000_000_000).allow
assert not choose_cohort([D0]*4,1,now_ns=t).allow
assert admissible_snapshot(0,32,10).waiting==0
assert admissible_snapshot(0,30,10).waiting==2

D=Snapshot(0,32,0);Q=Snapshot(0,31,1);Q2=Snapshot(0,30,2)
states=[[D]*4,[Q]*4,[Q2,Q,Q2,Q],[Q2]*4,[Snapshot(1,31,0),D,D,D]]*16
def worker(directory,rank,barrier,queue):
 try:
  c=BalancedCohortCoordinator(directory,rank,timeout_ms=100,policy="wall_cohort",max_wait_ms=5000)
  rows=[]
  for step,ss in enumerate(states):
   barrier.wait(10)
   x=c.exchange(1,step,ss[rank])
   rows.append((x.allow,x.reason,x.demand_mask,x.prefill_quota))
  c.close();queue.put((rank,rows,None))
 except BaseException as e:queue.put((rank,[],repr(e)))

if __name__=="__main__":
 ctx=mp.get_context("fork");queue=ctx.Queue();barrier=ctx.Barrier(4)
 td=tempfile.mkdtemp(prefix="rendezvous-",dir=HERE)
 ps=[ctx.Process(target=worker,args=(td,r,barrier,queue)) for r in range(4)]
 for p in ps:p.start()
 rows=[queue.get(timeout=20) for _ in ps]
 for p in ps:p.join(5);assert p.exitcode==0
 rows.sort();assert not any(x[2] for x in rows),rows
 for step,ss in enumerate(states):
  actual=[x[1][step] for x in rows]
  assert len({x[:3] for x in actual})==1,(step,actual)
  assert all(x[3]==(admission_quota(ss,r) if x[0] else 0) for r,x in enumerate(actual)),(step,actual)
 missing=tempfile.mkdtemp(prefix="missing-",dir=HERE)
 c=BalancedCohortCoordinator(missing,0,timeout_ms=2,policy="wall_cohort")
 x=c.exchange(0,0,Q);assert x.allow and not x.coordinated and x.prefill_quota==-1;c.close()
 # A late peer sees the committed native fallback too.
 c=BalancedCohortCoordinator(missing,1,timeout_ms=2,policy="wall_cohort")
 x=c.exchange(0,0,Q);assert x.allow and not x.coordinated and x.prefill_quota==-1;c.close()
 new,old=source.transformed()
 (HERE/"schedule.patch").write_text("".join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile="native",tofile="slot_cohort")))
 result={"passed":True,"CPU_only":True,"real_native_schedule_cases":cases,
         "policy_cases":policy_cases,"four_process_epochs":len(states),
         "bounded_timeout_and_late_peer":True,"decode_K4_KV_preserved":True,
         "running_prefill_pause_allocation_failure":True,"GPU_validated":False}
 (HERE/"scheduler-cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n")
 print(json.dumps(result,indent=2))
