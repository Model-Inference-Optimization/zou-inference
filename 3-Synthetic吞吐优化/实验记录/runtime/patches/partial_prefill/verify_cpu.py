"""CPU gate: exact quota transformation, real schedule accounting, four-peer protocol."""
from pathlib import Path
from dataclasses import replace
import sys,json,itertools,tempfile,multiprocessing as mp,hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from phase_coord_20261114.policy import Snapshot,REASONS
from balanced_k4_20261115.policy import QuotaDecision,admission_quota
from partial_prefill.policy import cap_partial
from partial_prefill.coordinator import PartialPrefillCoordinator
cases=0
for allow,coordinated,reason,mask,q in itertools.product((False,True),(False,True),REASONS,range(16),(-1,0,1,2)):
 d=QuotaDecision(allow,reason,-1,mask,17,coordinated,q)
 got=cap_partial(d)
 cap=allow and coordinated and reason=="wall_age_release" and 0<mask<15 and q>1
 assert got==replace(d,prefill_quota=1) if cap else got is d
 assert replace(got,prefill_quota=q)==d
 cases+=1
# CPU fixture alone contains an obsolete venv path. Relocate that read-only
# source in memory; do not edit source pins, fixture files or the shared runtime.
import importlib.machinery
_native_get_code=importlib.machinery.SourceFileLoader.get_code
def _cpu_fixture_code(self,fullname):
    if self.path.endswith('/composition_prefill_20261114/source.py'):
        src=Path(self.path).read_text()
        anchor='V=TASK/"runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm"'
        assert src.count(anchor)==1
        src=src.replace(anchor,'V=Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm")')
        return compile(src,self.path,'exec',dont_inherit=True)
    return _native_get_code(self,fullname)
importlib.machinery.SourceFileLoader.get_code=_cpu_fixture_code
# Execute only the inert fixtures/helpers of the real pinned schedule test.
fixture=HERE.parent/"balanced_k4_20261115/verify_scheduler_cpu.py"
head=fixture.read_text().split("\ncases=0",1)[0]
ns={"__file__":str(fixture),"__name__":"partial_schedule_fixtures"}
exec(compile(head,str(fixture),"exec"),ns)
schedule_cases=0
for decode,waiting,allow,coordinated,mask,q in itertools.product((0,8,16,30,31,32),(0,1,2,4),(False,True),(False,True),(0,7,15),(-1,0,1,2)):
 d=QuotaDecision(allow,"wall_age_release",-1,mask,0,coordinated,q)
 capped=cap_partial(d)
 h=ns["make"](decode,0,waiting,capped.prefill_quota,allow=allow,coordinated=coordinated)
 h._task3_phase_last=capped
 out=ns["candidate"](h,False)
 ns["check"](h,out,decode)
 n=sum(k.startswith("w") for k in out.num_scheduled_tokens)
 if capped.coordinated and capped.prefill_quota>=0:assert n<=capped.prefill_quota
 schedule_cases+=1
# Already-running prefill and native fallbacks are unchanged.
for decode in (0,8,30):
 h=ns["make"](decode,1,4,0)
 out=ns["candidate"](h,True);ns["check"](h,out,decode)
 assert out.num_scheduled_tokens["p0"]==4096
 assert not any(k.startswith("w") for k in out.num_scheduled_tokens)
D=Snapshot(0,16,0);Q1=Snapshot(0,16,1);Q2=Snapshot(0,16,2);P=Snapshot(1,15,0)
states=[[D]*4,[Q2,Q2,D,Q2],[Q2]*4,[Q1,Q2,D,Q2],[P,Q2,D,Q2],[Q1]*4]*12
def worker(directory,rank,barrier,queue):
 try:
  c=PartialPrefillCoordinator(directory,rank,timeout_ms=100,policy="wall_cohort",max_wait_ms=0)
  rows=[]
  for step,ss in enumerate(states):
   barrier.wait(10);d=c.exchange(1,step,ss[rank])
   rows.append((d.allow,d.reason,d.demand_mask,d.prefill_quota))
  c.close();queue.put((rank,rows,None))
 except BaseException as e:queue.put((rank,[],repr(e)))
if __name__=="__main__":
 ctx=mp.get_context("fork");queue=ctx.Queue();barrier=ctx.Barrier(4)
 with tempfile.TemporaryDirectory(prefix="gate-",dir=HERE) as td:
  ps=[ctx.Process(target=worker,args=(td,r,barrier,queue)) for r in range(4)]
  for p in ps:p.start()
  rows=sorted(queue.get(timeout=30) for _ in ps)
  for p in ps:p.join(5);assert p.exitcode==0
  assert not any(x[2] for x in rows),rows
  for step,ss in enumerate(states):
   actual=[x[1][step] for x in rows]
   assert len({x[:3] for x in actual})==1,(step,actual)
   for r,x in enumerate(actual):
    expected=admission_quota(ss,r) if x[0] else 0
    if x[0] and x[1]=="wall_age_release" and 0<x[2]<15 and expected>1:expected=1
    assert x[3]==expected,(step,r,x,expected)
 with tempfile.TemporaryDirectory(prefix="missing-",dir=HERE) as td:
  for rank in (0,1):
   c=PartialPrefillCoordinator(td,rank,timeout_ms=2,policy="wall_cohort")
   x=c.exchange(0,0,Q2)
   assert x.allow and not x.coordinated and x.prefill_quota==-1
   c.close()
 result=dict(passed=True,CPU_only=True,decision_cases=cases,real_schedule_cases=schedule_cases,
  four_process_epochs=len(states),missing_late_peer_preserved=True,decode_K4_KV_preserved=True,
  source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")},
  GPU_validated=False)
 with (HERE/"cpu-gate.json").open("x") as f:json.dump(result,f,indent=2)
 print(json.dumps(result,indent=2))
