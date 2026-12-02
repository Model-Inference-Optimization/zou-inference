"""CPU-only policy semantics and cost comparisons; no GPU/model imports."""
import asyncio, copy, importlib, json, math, sys
from pathlib import Path
from types import SimpleNamespace as NS
ROOT=Path("/home/zoujiarui/aiinfra/task4")
sys.path.insert(0,str(ROOT/"runtime/patches"))
from task4_workload_router_next.routing import WorkloadRouter,residual_work,install_on
from task4_workload_router.routing import WorkloadRouter as OldRouter
from task4_workload_router.telemetry import request_key
import task4_workload_router_next.routing as nxt
checks={}
def snapshot(rows=None,orphans=None,kv=0.1):
 return dict(token_budget=8576,max_seqs=32,kv=kv,requests=rows or{},orphan_requests=orphans or{})
loads=[(0,0,.1,1)]*4
# Same residual tokens but different context become different real work priors.
rs=[snapshot({str(i):{"prompt":L,"remaining":4096,"admission_pending":False}})for i,L in enumerate([131072,65536,32768,8192])]
a=WorkloadRouter();chosen,_,scores=a.choose_work([],4096,loads,rs,now=1)
checks["equal_residual_context_sensitive"]=chosen==3 and scores[0]>scores[1]>scores[2]>scores[3]
checks["residual_linear_part_preserved"]=residual_work(4096,4096)>4096
checks["empty_residual_zero"]=residual_work(131072,0)==0
# Long cached affinity still competes with genuinely cold paths, not overwritten by raw admission.
key=b"same-prefix";a.remember([(124928,key)],2,now=1)
a.register("request1",2,131072,124928,[(124928,key)])
k=request_key("request1")
ss=[snapshot(),snapshot(),snapshot({k:{"prompt":131072,"remaining":131072,"admission_pending":True}}),snapshot()]
_,_,sc=a.choose_work([],4096,loads,ss,now=1)
expected=residual_work(131072,6144)+8576/32+residual_work(4096,4096)
checks["admission_pending_cached_work_preserved"]=math.isclose(sc[2],expected)
ss[2]["requests"][k]["admission_pending"]=False
_,_,sc2=a.choose_work([],4096,loads,ss,now=1)
checks["postlookup_actual_miss_authoritative"]=sc2[2]>sc[2]
checks["pending_prompt_map_populated"]=a._next_prompt_lengths[k]==131072
# Actual prefix feedback must still only invalidate exact stale prefix, no GPUwide multiplier.
x=a.pending["request1"];x.registered_at=2
a.observe(NS(request_id="request1",prefill_stats=NS(num_local_cached_tokens=0,num_cached_tokens=235008,num_external_cached_tokens=235008),new_token_ids=[],finished=False))
checks["external_feedback_separate"]=a.counts["actual_cached_tokens"]==0 and a.counts["external_cached_tokens"]==235008
checks["local_miss_invalidates_exact_prefix"]=not a.matches([(124928,key)],4,now=3)[2]
# Abort requested is not finish, keeps pending charge and promptlength.
a.pending["request1"].abort_requested=True
checks["abort_charge_retained"]="request1"in a.pending and k in a._next_prompt_lengths
a.finish(iter(["request1"]))
checks["finish_removes_prompt_metadata"]=not a.pending and not a._next_prompt_lengths
# Already aborted in-flight work still charged once, no dropped orphan.
b=WorkloadRouter();b.register("orphan",1,32768,0,[])
orphan=request_key("orphan")
osn=[snapshot(),snapshot(orphans={orphan:4096}),snapshot(),snapshot()]
_,_,scr=b.choose_work([],4096,loads,osn,now=1)
checks["orphan_not_doublecounted"]=math.isclose(scr[1],4096+8576/32+residual_work(4096,4096))
# Fresh wrapper keeps upstream routing semantics and original fields restored.
class Client:
 client_count=1
 def __init__(self):
  self.reqs_in_flight={};self.core_engines=[0,1,2,3];self.engine_inflight=[0]*4
  self.lb_engines=[[0,0,.1]for _ in range(4)];self.eng_start_index=0
 def get_core_engine_for_request(self,request):
  return request.data_parallel_rank if request.data_parallel_rank is not None else 3
 async def process_engine_outputs(self,outputs):pass
 async def abort_requests_async(self,request_ids):pass
install_on(Client,reader_factory=lambda:NS(read=lambda n:[snapshot()for _ in range(n)]))
c=Client()
req=NS(request_id="explicit",data_parallel_rank=2,prompt_token_ids=[1]*16,mm_features=None,prompt_embeds=None,pooling_params=None,lora_request=None,resumable=False)
checks["explicit_rank_preserved"]=c.get_core_engine_for_request(req)==2 and req.data_parallel_rank==2
checks["next_class_created"]=isinstance(c._task4_workload_router,WorkloadRouter)
req2=copy.copy(req);req2.request_id="implicit";req2.data_parallel_rank=None
c.get_core_engine_for_request(req2)
checks["rank_hint_restored"]=req2.data_parallel_rank is None
salt_req=copy.copy(req);salt_req.prompt_token_ids=[1]*4096;salt_req.cache_salt="namespace-A"
salt_req2=copy.copy(salt_req);salt_req2.cache_salt="namespace-B"
checks["fingerprint_exact_upstream"]=WorkloadRouter().fingerprints(salt_req)==OldRouter().fingerprints(salt_req)
checks["salt_namespace_isolation"]=WorkloadRouter().fingerprints(salt_req)!=WorkloadRouter().fingerprints(salt_req2)

asyncio.run(c.abort_requests_async(["implicit"]))
checks["wrapper_abort_keeps_charge"]=c._task4_workload_router.pending["implicit"].abort_requested
try:install_on(Client);checks["stacking_rejected"]=False
except RuntimeError:checks["stacking_rejected"]=True
for val in [(float("inf"),1),(1,float("nan"))]:
 try:residual_work(*val);checks["nonfinite_rejected_"+str(val)]=False
 except ValueError:checks["nonfinite_rejected_"+str(val)]=True
print(json.dumps({"CPU_only":True,"GPU_used":False,"passed":all(checks.values()),"checks":checks,
 "limits":"Analytic uncalibrated schedulingprior. No service activation, throughput or modelquality claim."},indent=2))
raise SystemExit(0 if all(checks.values())else 1)
