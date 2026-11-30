"""Execute real pinned native scheduling with CPU KV fixtures."""
from pathlib import Path
from collections import Counter
from types import MethodType
import sys,json,difflib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from whole_prefill_20261115 import source
fixture=HERE.parent/"composition_prefill_20261114/verify_cpu.py"
text=fixture.read_text();head=text.split("\ncount=0;examples=[]",1)[0]
assert text!=head
ns={"__file__":str(fixture),"__name__":"whole_prefill_cpu_fixtures"}
exec(compile(head,str(fixture),"exec"),ns)
Req,Harness,Status=(ns[k] for k in ("Req","Harness","Status"))
candidate=source.compile_schedule(ns["native"])
from phase_coord_20261114.source import compile_schedule
baseline=compile_schedule(ns["native"])
def make(d,p,w,order,cap=8448,query=4096,phase=False):
    dr=[Req("d"+str(i),131100,4) for i in range(d)]
    pr=[Req("p"+str(i),131072-query,query) for i in range(p)]
    wr=[Req("w"+str(i),0,4096,Status.WAITING) for i in range(w)]
    h=Harness(pr+dr if order=="prefill_first" else dr+pr,wr)
    h.max_num_scheduled_tokens=cap;h.scheduler_config.max_num_batched_tokens=cap
    h._task3_phase_defer=phase;h._task3_whole_stats=Counter()
    h._task3_observe_whole=lambda output,remaining:None
    return h
count=0;examples=[]
for d in (0,1,8,16,24,28,30,31,32):
 for p in sorted({0,min(1,32-d),min(2,32-d),32-d}):
  for w in (0,4,32):
   for order in ("prefill_first","decode_first"):
    for phase in (False,True):
     h=make(d,p,w,order,phase=phase);y=candidate(h)
     assert y.total_num_scheduled_tokens<=8448
     assert sum(y.num_scheduled_tokens.values())+3*len(y.num_scheduled_tokens)<=8448
     assert all(y.num_scheduled_tokens.get("d"+str(i))==4 for i in range(d)),(d,p,w,order,phase,y.num_scheduled_tokens)
     assert all(y.scheduled_spec_decode_tokens["d"+str(i)]==[0,1,2] for i in range(d))
     assert all(v==4096 for k,v in y.num_scheduled_tokens.items() if k.startswith(("p","w"))),(d,p,w,y.num_scheduled_tokens)
     assert all(t==126976 for _,t in h.kv_cache_manager.hits)
     assert all(r.num_in_flight_tokens==y.num_scheduled_tokens[r.request_id] for r in h.running if r.request_id in y.num_scheduled_tokens)
     if phase and d:assert all(k.startswith("d") for k in y.num_scheduled_tokens)
     count+=1
# Important exact case: two 4K fresh prefixes plus all other active decodes.
for d in (0,8,24,30):
 a=make(d,0,32,"decode_first",cap=8192)
 b=make(d,0,32,"decode_first",cap=8448)
 x,y=baseline(a),candidate(b)
 assert sum(k.startswith("w") for k in y.num_scheduled_tokens)==2
 examples.append({"decodes":d,"native":x.num_scheduled_tokens,"candidate":y.num_scheduled_tokens})
# Cold history, final partial prefill, pause and allocation failures.
for query in (1,4,5,1024,4095,4096,4097,126976):
 h=make(0,1,0,"prefill_first",query=query);y=candidate(h)
 assert 0<y.total_num_scheduled_tokens<=8448
 if 4<query<=4096:assert y.num_scheduled_tokens["p0"]==query
h=make(8,1,0,"prefill_first");h._pause_state=ns["Pause"].PAUSED_ALL
assert candidate(h).total_num_scheduled_tokens==0
h=make(0,0,1,"decode_first");h.kv_cache_manager.fail_on.add("w0")
assert candidate(h).total_num_scheduled_tokens==0
new,old=source.transformed()
(HERE/"schedule.patch").write_text("".join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile="native",tofile="whole_prefill")))
result={"passed":True,"CPU_only":True,"cases":count,"cold_and_partial_cases":8,
        "decode_and_K3_preserved":True,"KV_accounting_preserved":True,"pause_and_allocation_failure":True,
        "examples":examples,"GPU_qualified":False}
(HERE/"cpu-evidence.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
