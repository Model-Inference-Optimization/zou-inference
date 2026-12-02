"""CPU-only K5 profile: actual native graph/DP/schedule bodies and source closure."""
from pathlib import Path
from types import SimpleNamespace as S,MethodType,ModuleType
from dataclasses import dataclass,replace
from collections import defaultdict,Counter
from unittest.mock import patch
import ast,copy,itertools,enum,bisect,json,sys,hashlib,tempfile,contextlib,io
import torch
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent))
from k5_context_profile import profile
from balanced_k4_20261115 import overlay,ragged_overlay,ragged_policy,mixed_overlay,mixed_policy,binding

# Capture real native DSpark/DFlash class source identities before profile binding.
V=Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm")
draft_paths=[V/x for x in ["v1/worker/gpu/spec_decode/dspark/speculator.py",
 "v1/worker/gpu/spec_decode/dflash/speculator.py","v1/worker/gpu/spec_decode/dflash/cudagraph.py"]]
draft_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in draft_paths}
state=profile.install_profile_bindings()
assert profile.install_profile_bindings() is state
assert overlay.PROFILE==profile.PROFILE
assert ragged_overlay.plan is ragged_policy.plan
assert all(getattr(getattr(m,n),"_syn_k5_profile",None)==profile.PROFILE
 for m,n in [(overlay,"eligible"),(overlay,"make_manager_init"),(overlay,"install"),
 (mixed_overlay,"install_worker"),(mixed_policy,"decide"),(ragged_policy,"plan"),(binding,"install")])

ns=dict(__name__=__name__,torch=torch,np=np,enum=enum,bisect=bisect,dataclass=dataclass,
 replace=replace,defaultdict=defaultdict,product=itertools.product,groupby=itertools.groupby,
 cdiv=lambda a,b:(a+b-1)//b,get_pp_group=lambda:S(is_first_rank=True,is_last_rank=True),
 current_platform=S(get_global_graph_pool=lambda:None),is_breakable_cudagraph_enabled=lambda c:False)
def nodes(rel,names,cls=None):
 tree=ast.parse((V/rel).read_text())
 body=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls).body if cls else tree.body
 return [copy.deepcopy(n) for n in body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
def execute(items,rel):
 mod=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),*items],type_ignores=[])
 exec(compile(ast.fix_missing_locations(mod),str(V/rel),"exec"),ns)
execute(nodes("config/compilation.py",{"CUDAGraphMode","decode_cudagraph_capture_shapes",
 "decode_cudagraph_capture_max_tokens","varlen_decode_cudagraph_capture_grid"}),"config/compilation.py")
execute(nodes("v1/worker/ubatch_utils.py",{"get_num_ubatches","check_ubatch_thresholds"}),"v1/worker/ubatch_utils.py")
execute(nodes("config/vllm.py",{"get_varlen_decode_cudagraph_token_sizes"},"VllmConfig"),"config/vllm.py")
rel="v1/worker/gpu/cudagraph_utils.py"
execute(nodes(rel,{"BatchExecutionDescriptor","_is_compatible"}),rel)
execute([ast.ClassDef(name="Manager",bases=[],keywords=[],body=nodes(rel,{"__init__",
 "_build_lora_dispatch_map","_resolve_effective_loras","_maybe_ubatch_twin","_init_candidates","dispatch"},"CudaGraphManager"),decorator_list=[])],rel)
Mode,Desc,Manager=(ns[x] for x in ("CUDAGraphMode","BatchExecutionDescriptor","Manager"))
cfg=S(model_config=S(max_model_len=327680,hf_text_config=S(architectures=["DeepseekV4ForCausalLM"],
 index_head_dim=128,index_n_heads=64,index_topk=512)),
 parallel_config=S(tensor_parallel_size=1,data_parallel_size=4,pipeline_parallel_size=1,
 enable_expert_parallel=True,enable_dbo=True,all2all_backend="allgather_reducescatter",
 enable_fault_tolerance=False,enable_eplb=False,use_ubatching=True,num_ubatches=2,
 decode_context_parallel_size=1,prefill_context_parallel_size=1,
 dbo_decode_token_threshold=256,dbo_prefill_token_threshold=256),
 speculative_config=S(method="dspark",num_speculative_tokens=5,enable_adaptive_verification=False,prefill_context_kv_only=False),
 attention_config=S(resolve_indexer_kv_dtype=lambda x:x),kernel_config=S(moe_backend="b12x"),
 scheduler_config=S(max_num_seqs=32,max_num_batched_tokens=8576),lora_config=None,
 cache_config=S(use_kda_recoverssm=False),uniform_decode_query_len=6,performance_mode="throughput",
 compilation_config=S(prefill_cudagraph_capture_token_sizes=[],decode_cudagraph_capture_request_sizes=list(range(1,33)),
 max_decode_cudagraph_capture_requests=32,max_decode_cudagraph_capture_tokens=192,max_cudagraph_capture_size=192))
cfg.get_varlen_decode_cudagraph_token_sizes=MethodType(ns["get_varlen_decode_cudagraph_token_sizes"],cfg)
assert overlay.eligible(cfg)
rejects=0
for group,key,value in [
 ("speculative_config","num_speculative_tokens",2),("speculative_config","num_speculative_tokens",3),("speculative_config","num_speculative_tokens",4),
 ("speculative_config","enable_adaptive_verification",True),("speculative_config","prefill_context_kv_only",True),
 ("model_config","max_model_len",132099),("model_config","max_model_len",132096),
 ("scheduler_config","max_num_batched_tokens",8192),("scheduler_config","max_num_batched_tokens",8448),
 ("scheduler_config","max_num_seqs",33),("parallel_config","enable_expert_parallel",False),
 ("parallel_config","enable_dbo",False),("parallel_config","tensor_parallel_size",2),
 ("parallel_config","dbo_decode_token_threshold",64),("parallel_config","enable_fault_tolerance",True),
 ("kernel_config","moe_backend","cutlass")]:
 obj=getattr(cfg,group);old=getattr(obj,key);setattr(obj,key,value)
 assert not overlay.eligible(cfg),(group,key,value)
 setattr(obj,key,old);rejects+=1
old=cfg.lora_config;cfg.lora_config=object();assert not overlay.eligible(cfg);cfg.lora_config=old;rejects+=1

target=Manager.__new__(Manager)
overlay.make_manager_init(Manager.__init__)(target,cfg,torch.device("cpu"),Mode.FULL_DECODE_ONLY,{6:32},ubatch_runner=object())
target._graphs_captured=True
assert target.varlen_decode and target.decode_query_len==6
assert all(d.max_query_len==6 and d.uniform_token_count is None and d.num_ubatches==1
 for d in target._capture_descs[Mode.FULL])
assert max(d.num_tokens for d in target._capture_descs[Mode.FULL])==192
try:overlay.make_manager_init(Manager.__init__)(Manager.__new__(Manager),cfg,torch.device("cpu"),Mode.FULL_DECODE_ONLY,{5:32})
except RuntimeError:pass
else:raise AssertionError("q5 target accepted")
# Draft uses native base class, no varlen conversion and q3 or q6 depending format.
for q in (5,6):
 draft=Manager(cfg,torch.device("cpu"),Mode.FULL_DECODE_ONLY,{q:32});draft._graphs_captured=True
 assert not draft.varlen_decode and all(d.uniform_token_count==q for d in draft._capture_descs[Mode.FULL])
dispatch=0
for n in range(1,33):
 for total in range(n,6*n+1):
  maxq=min(6,total-n+1)
  d=target.dispatch(n,total,6 if total==6*n else None,0,maxq)
  assert d.cg_mode==Mode.FULL and d.num_tokens>=total and d.max_query_len==6
  dispatch+=1
for n,total,q in [(33,192,6),(32,193,6),(32,192,7)]:
 assert target.dispatch(n,total,None,0,q).cg_mode==Mode.NONE

# Execute actual final ragged native consensus, including zero/padding and thresholds.
rel="v1/worker/gpu/dp_utils.py"
execute(nodes(rel,{"DPSyncState"}),rel)
Sync=ns["DPSyncState"]
@dataclass(frozen=True)
class RaggedSync(Sync):
 task3_lane_counts:tuple=()
ns["should_skip_dp_coordination"]=lambda:False
sync=ragged_overlay.compiled_sync(ns,RaggedSync)
vectors=[(n,n,n,n) for n in (0,1,3,4,32,64,127,128,129,160,191,192,193,255,256,257,8576)]
vectors += [(0,128,128,128),(1,160,160,8576),(128,123,116,1140),(8342,8341,8310,128),(3,5,7,129)]
consensus=0
for counts in vectors:
 matrix=torch.zeros((7,4),dtype=torch.int32)
 for rank,t in enumerate(counts):
  n=min(32,t);q=6 if max(counts)<=192 and t else None
  u=6 if q and t==6*n else None
  d=target.dispatch(n,t,u,0,q)
  matrix[:,rank]=torch.tensor([t,d.cg_mode.value,u or 0,q or -1,1,n,0])
 ns["get_dp_group"]=lambda:S(cpu_all_reduce_=lambda ten:ten.copy_(matrix))
 expected=ragged_policy.plan(counts,2)
 for rank,t in enumerate(counts):
  n=min(32,t);q=6 if max(counts)<=192 and t else None;u=int(matrix[2,rank]) or None
  d,s=sync(target,target.dispatch(n,t,u,0,q),t,n,u,4,rank,max_query_len=q,
   parallel_config=cfg.parallel_config,allow_ubatching=True,uniform_decode=u==6)
  if expected.enabled:
   assert d.cg_mode==Mode.NONE and d.num_ubatches==2 and tuple(s.num_tokens_across_dp.tolist())==counts
   assert s.task3_lane_counts==expected.lanes
   assert all(sum(l[r] for l in expected.lanes)==counts[r] for r in range(4))
  elif s is not None:assert not isinstance(s,RaggedSync)
  consensus+=1
for n in range(0,300):
 d=mixed_policy.decide([n]*4,enabled=True,num_ubatches=2,threshold=256)
 assert d.split==(n>=256)
 assert ragged_policy.plan([n]*4,2).enabled==(n>192)

# q6 global catalogue: large target bins packet, tiny bins deliberate native fallback.
from balanced_k4_packet_20261115.policy import ALLOWED_ROWS
grid=ns["varlen_decode_cudagraph_capture_grid"](192,False)
globals_=[4*n for n in grid]
assert all(n in ALLOWED_ROWS for n in globals_ if 128<=n<=640)
assert [n for n in globals_ if n>640]==[768]
assert [n for n in globals_ if n<128]==[4,8,16,32,40,48,56,64,80,96,112]

# Actual selected binder runs with inert structural surfaces, cannot restore K4.
struct=S();ragged_ext=S();packet_policy=S();packet=S()
structmod=ModuleType("structural_combo_20261114");structmod.extension=struct
ragmod=ModuleType("ragged_pipeline_20261114");ragmod.extension=ragged_ext
packetmod=ModuleType("mixed_packet_20261114");packetmod.policy=packet_policy;packetmod.overlay=packet
with patch.dict(sys.modules,{"structural_combo_20261114":structmod,
 "ragged_pipeline_20261114":ragmod,"mixed_packet_20261114":packetmod}):
 bound=binding.install()
assert struct.varlen is overlay and struct.install_mixed is mixed_overlay.install_worker
assert ragged_ext.overlay is ragged_overlay and ragged_ext.overlay.plan is ragged_policy.plan
assert bound["speculative_tokens"]==5 and bound["decode_query_bound"]==6 and bound["decode_max_rows"]==192
assert packet.MAX_GLOBAL_ROWS==34304 and packet_policy.MAX_LOCAL_ROWS==8576

# Existing real native schedule fixture head executes no artifact-writing tail.
fixture=HERE.parent/"composition_prefill_20261114/verify_cpu.py"
head=fixture.read_text().split("\ncount=0;examples=[]",1)[0]
anchor='source=load("composition_source_cpu",HERE/"source.py")'
assert head.count(anchor)==1
head=head.replace(anchor,anchor+";source.V=Path("+repr(str(V))+")",1)
fns={"__file__":str(fixture),"__name__":"k5_schedule_fixtures"}
exec(compile(head,str(fixture),"exec"),fns)
from k5_context_profile.source import compile_schedule
schedule=compile_schedule(fns["native"])
Req,Harness,Status,Pause=(fns[x] for x in ("Req","Harness","Status","Pause"))
from balanced_k4_20261115.policy import QuotaDecision,Snapshot,admission_quota
def make(d,w,q,coordinated=True,query=None):
 running=[Req("d"+str(i),131100,6) for i in range(d)]
 if query is not None:running.append(Req("p",131072-query,query))
 h=Harness(running,[Req("w"+str(i),0,4096,Status.WAITING) for i in range(w)])
 h.max_num_scheduled_tokens=h.scheduler_config.max_num_batched_tokens=8576
 h.max_model_len=327680
 h.num_lookahead_tokens=h.num_spec_tokens=5
 h.vllm_config.speculative_config.max_num_new_slots_for_drafting=5
 h._task3_phase_defer=False
 h._task3_phase_last=QuotaDecision(True,"all_ranks_ready",-1,15,0,coordinated,q)
 h._task3_slot_stats=Counter();h._task3_whole_stats=Counter();h._task3_observe_whole=lambda*a:None
 return h
schedcases=0
for d in (0,1,8,24,28,30,31,32):
 for w in (0,1,2,4,32):
  for quota in (-1,0,1,2):
   for throttle in (False,True):
    for coordinated in (False,True):
     h=make(d,w,quota,coordinated)
     out=schedule(h,throttle)
     assert out.total_num_scheduled_tokens+5*len(out.num_scheduled_tokens)<=8576
     assert len(h.running)<=32
     for i in range(d):
      assert out.num_scheduled_tokens["d"+str(i)]==6
      assert out.scheduled_spec_decode_tokens["d"+str(i)]==[0,1,2,3,4]
     if coordinated and quota>=0:assert sum(k.startswith("w") for k in out.num_scheduled_tokens)<=quota
     assert all(n==4096 for k,n in out.num_scheduled_tokens.items() if k.startswith("w"))
     touched={x[0] for x in h.kv_cache_manager.calls}
     assert all(r.request_id not in touched for r in h.waiting)
     schedcases+=1
for query in (1,3,4,5,6,7,1024,4095,4096,4097):
 h=make(0,0,-1,query=query);out=schedule(h)
 assert 0<out.total_num_scheduled_tokens<=8576
 if 6<query<=4096:assert out.num_scheduled_tokens["p"]==query
 schedcases+=1
for pause in (Pause.PAUSED_ALL,Pause.PAUSED_NEW):
 h=make(8,4,2);h._pause_state=pause;out=schedule(h)
 assert (out.total_num_scheduled_tokens==0) if pause==Pause.PAUSED_ALL else all(k.startswith("d") for k in out.num_scheduled_tokens)
h=make(0,4,1);h.kv_cache_manager.fail_on.add("w0");assert schedule(h).total_num_scheduled_tokens==0
# Actual adapted scheduler observer and source expression, inert Async base.
tree=ast.parse((HERE/"scheduler.py").read_text())
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
observer=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="_task3_observe_whole")
scope=dict(json=json,sys=sys)
exec(compile(ast.fix_missing_locations(ast.Module(body=[observer],type_ignores=[])),"<k5observer>","exec"),scope)
o=S(_task3_whole_stats=Counter(),vllm_config=S(parallel_config=S(data_parallel_rank=0)))
scope[observer.name](o,S(total_num_scheduled_tokens=13,num_scheduled_tokens={"d":6,"p":7}),{"d":6,"p":7})
assert o._task3_whole_stats["prefill_rows"]==7 and o._task3_whole_stats["decode_or_short_rows"]==6
assert ast.unparse(next(n for n in cls.body if isinstance(n,ast.Assign)).value)=="compile_schedule(Scheduler.schedule)"

# Selected bounded30s coordinator remains same CPU policy and timeout fallback.
from cohort_window.coordinator import ExtendedCohortCoordinator
import os
with tempfile.TemporaryDirectory(prefix="k5-coordinator-",dir=HERE) as td,patch.dict(os.environ,{"SYN_COHORT_MAX_WAIT_MS":"30000"}):
 c=ExtendedCohortCoordinator(td,0,timeout_ms=2,policy="wall_cohort",max_wait_ms=10000)
 assert c.max_wait_ns==30000000000
 decision=c.exchange(0,0,Snapshot(0,16,1))
 assert decision.allow and not decision.coordinated and decision.prefill_quota==-1
 c.close()

for p in draft_paths:assert hashlib.sha256(p.read_bytes()).hexdigest()==draft_hashes[str(p)]
original=json.loads((ROOT/"records/original-source-manifest.json").read_text())
for row in original["files"]:assert hashlib.sha256((ROOT/row["file"]).read_bytes()).hexdigest()==row["sha256"]
assert not torch.cuda.is_initialized()
evidence=dict(passed=True,CPU_only=True,GPU_qualified=False,cuda_initialized=False,
 config_negative_cases=rejects,actual_native_dispatch_cases=dispatch,actual_consensus_rank_cases=consensus,
 actual_native_schedule_cases=schedcases,native_draft_sources_unchanged=draft_hashes,
 final_binding_checked=True,q6_global_graph_rows=globals_,small_bins_fallback=[n for n in globals_ if n<128],
 bounded30s_timeout_native_fallback=True,original_source_files_unchanged=len(original["files"]),
 profile=state,source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")})
with (HERE/"cpu-evidence.json").open("x") as f:json.dump(evidence,f,indent=2)
print(json.dumps({k:v for k,v in evidence.items() if k not in ("profile","native_draft_sources_unchanged")},indent=2))
