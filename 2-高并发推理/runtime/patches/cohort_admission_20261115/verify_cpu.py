from pathlib import Path
import json,sys,random,tempfile,multiprocessing as mp
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from phase_coord_20261114.policy import Snapshot
from cohort_admission_20261115.policy import choose_cohort
from cohort_admission_20261115.coordinator import CohortAdmissionCoordinator
D=Snapshot(0,32,0); Q=Snapshot(0,31,1); Q2=Snapshot(0,30,2)
t=10_000_000_000
assert not choose_cohort([D]*4,0,now_ns=t).allow
assert not choose_cohort([Q]*4,1,now_ns=t).allow
assert choose_cohort([Q2]*4,2,now_ns=t).allow
assert choose_cohort([Q]*4,2,now_ns=t,token_budget=4099).allow
assert choose_cohort([Snapshot(1,31,0),D,D,D],3,now_ns=t).allow
assert choose_cohort([Snapshot(0,0,1),D,D,D],3,now_ns=t).allow
# No request can be held longer than the configured maximum, at any occupancy.
rng=random.Random(731);cases=0
for cap in [0,1_000_000,100_000_000,500_000_000,5_000_000_000]:
 for _ in range(1000):
  states=[Snapshot(rng.randrange(2),rng.randrange(33),rng.randrange(33)) for _ in range(4)]
  x=choose_cohort(states,1,t,cap,t+cap)
  if any(s.pending for s in states):assert x.allow
  assert x.demand_mask==sum(1<<i for i,s in enumerate(states) if s.pending)
  cases+=1
# Immutable decisions and bounded timeout use the real mmap/flock protocol.
def worker(directory,rank,barrier,queue):
 try:
  c=CohortAdmissionCoordinator(directory,rank,timeout_ms=50,policy="wall_cohort",max_wait_ms=5000)
  rows=[]
  states=[[D]*4,[Q,D,D,D],[Q]*4,[Q2]*4,[D]*4,[Snapshot(1,31,0),D,D,D]]*4
  for step,ss in enumerate(states):
   barrier.wait(5)
   x=c.exchange(1,step,ss[rank]);rows.append((x.allow,x.reason,x.demand_mask))
  c.close();queue.put((rank,rows,None))
 except BaseException as e:queue.put((rank,[],repr(e)))
if __name__=="__main__":
 ctx=mp.get_context("fork");q=ctx.Queue();bar=ctx.Barrier(4)
 td=tempfile.mkdtemp(prefix="cpu-",dir=HERE)
 ps=[ctx.Process(target=worker,args=(td,r,bar,q)) for r in range(4)]
 for p in ps:p.start()
 rows=[q.get(timeout=10) for p in ps]
 for p in ps:p.join(3);assert p.exitcode==0
 rows.sort();assert not any(x[2] for x in rows),rows
 assert all(x[1]==rows[0][1] for x in rows),rows
 assert rows[0][1][2][0] is False and rows[0][1][3][0] is True
 td2=tempfile.mkdtemp(prefix="missing-peer-",dir=HERE)
 c=CohortAdmissionCoordinator(td2,0,timeout_ms=2,policy="wall_cohort",max_wait_ms=5000)
 x=c.exchange(0,0,Q);assert x.allow and x.reason=="timeout_native";c.close()
 result={"cpu_only":True,"age_bound_cases":cases,"real_four_process_epochs":len(rows[0][1]),"all_ranks_agree":True,"missing_peer_native_fallback":True,"full_gpu_result":None,"changes_model_math":False}
 (HERE/"cpu-evidence.json").write_text(json.dumps(result,indent=2))
 print(json.dumps(result,indent=2))
