"""Execute actual B4-transformed native scheduler; inert KV and CPU imports only."""
from pathlib import Path
from types import SimpleNamespace as S,ModuleType,MethodType
from collections import Counter
from unittest.mock import patch
import ast,copy,hashlib,json,os,sys,tempfile
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent))
from prefill_batch import profile
state=profile.install_profile_bindings()
assert profile.install_profile_bindings() is state
assert profile.assert_bindings()
from balanced_k4_20261115 import overlay,ragged_overlay,ragged_policy,mixed_overlay,mixed_policy,binding,policy,cohort_policy
assert state["speculative_tokens"]==4 and state["target_query_bound"]==5
assert state["max_target_decode_rows"]==160 and state["max_whole_prefill_rows"]==4096
assert ragged_overlay.plan is ragged_policy.plan and policy.capacity_choose is cohort_policy.choose_cohort
V=Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm")
cfg=S(model_config=S(max_model_len=327680,hf_text_config=S(architectures=["DeepseekV4ForCausalLM"],
 index_head_dim=128,index_n_heads=64,index_topk=512)),parallel_config=S(tensor_parallel_size=1,
 data_parallel_size=4,pipeline_parallel_size=1,enable_expert_parallel=True,enable_dbo=True,
 all2all_backend="allgather_reducescatter",enable_fault_tolerance=False,enable_eplb=False,
 use_ubatching=True,num_ubatches=2,decode_context_parallel_size=1,prefill_context_parallel_size=1,
 data_parallel_size_local=4,data_parallel_rank=0,dbo_decode_token_threshold=256,dbo_prefill_token_threshold=256),
 speculative_config=S(method="dspark",num_speculative_tokens=4,enable_adaptive_verification=False,
 prefill_context_kv_only=False),attention_config=S(resolve_indexer_kv_dtype=lambda x:x),
 kernel_config=S(moe_backend="b12x"),scheduler_config=S(max_num_seqs=32,max_num_batched_tokens=17152),lora_config=None)
assert overlay.eligible(cfg)
rejects=0
for group,key,value in [
 ("speculative_config","num_speculative_tokens",3),("speculative_config","num_speculative_tokens",5),
 ("speculative_config","enable_adaptive_verification",True),("speculative_config","prefill_context_kv_only",True),
 ("scheduler_config","max_num_batched_tokens",8576),("scheduler_config","max_num_batched_tokens",17151),
 ("scheduler_config","max_num_batched_tokens",17153),("scheduler_config","max_num_seqs",33),
 ("parallel_config","enable_expert_parallel",False),("parallel_config","enable_dbo",False),
 ("parallel_config","tensor_parallel_size",2),("parallel_config","data_parallel_size",2),
 ("parallel_config","pipeline_parallel_size",2),("parallel_config","dbo_decode_token_threshold",64),
 ("parallel_config","enable_fault_tolerance",True),("parallel_config","enable_eplb",True),
 ("parallel_config","all2all_backend","deepep_low_latency"),("kernel_config","moe_backend","cutlass"),
 ("model_config","max_model_len",8192)]:
 obj=getattr(cfg,group);old=getattr(obj,key);setattr(obj,key,value)
 assert not overlay.eligible(cfg),(group,key,value)
 setattr(obj,key,old);rejects+=1
cfg.lora_config=object();assert not overlay.eligible(cfg);cfg.lora_config=None;rejects+=1

# Real native scheduler and request state-update bodies, inert KV.
fixture=HERE.parent/"composition_prefill_20261114/verify_cpu.py"
head=fixture.read_text().split("\ncount=0;examples=[]",1)[0]
anchor='source=load("composition_source_cpu",HERE/"source.py")'
assert head.count(anchor)==1
head=head.replace(anchor,anchor+";source.V=Path("+repr(str(V))+")",1)
fns={"__file__":str(fixture),"__name__":"prefill_batch_schedule_fixtures"}
exec(compile(head,str(fixture),"exec"),fns)
from balanced_k4_20261115 import source
schedule=source.compile_schedule(fns["native"])
baseline_schedule=schedule
Req,Harness,Status,Pause=(fns[n] for n in ("Req","Harness","Status","Pause"))
from balanced_k4_20261115.policy import QuotaDecision,Snapshot,admission_quota,choose_cohort
def make(d,w,q,coordinated=True,query=4100,draft_slots=0,streaming=0,allow=True):
 running=[Req("d"+str(i),4200,5,prompt=4100) for i in range(d)]
 waiting=[Req("w"+str(i),0,query,Status.WAITING,prompt=query) for i in range(w)]
 h=Harness(running,waiting)
 h.max_num_scheduled_tokens=h.scheduler_config.max_num_batched_tokens=17152
 h.max_model_len=327680
 h.num_lookahead_tokens=h.num_spec_tokens=4
 h.vllm_config.speculative_config.max_num_new_slots_for_drafting=draft_slots
 h.num_waiting_for_streaming_input=streaming
 h._get_local_prefix_cache_hit=lambda r,*a:(fns["Blocks"](),0,0,False)
 h._task3_phase_defer=not allow
 h._task3_phase_last=QuotaDecision(allow,"all_ranks_ready",-1,15,0,coordinated,q)
 h._task3_slot_stats=Counter();h._task3_whole_stats=Counter();h._task3_observe_whole=lambda*a:None
 return h

cases=0;partial4100=0
for slots in (0,4):
 for d in (0,1,8,16,24,28,29,30,31,32):
  for w in (0,1,2,3,4,8):
   for quota in (-1,0,1,2,3,4):
    for coordinated in (False,True):
     for throttle in (False,True):
      h=make(d,w,quota,coordinated,draft_slots=slots)
      out=schedule(h,throttle)
      assert out.total_num_scheduled_tokens<=17152
      assert out.total_num_scheduled_tokens+slots*len(out.num_scheduled_tokens)<=17152
      assert len(h.running)+h.num_waiting_for_streaming_input<=32
      for i in range(d):
       assert out.num_scheduled_tokens.get("d"+str(i))==5
       assert out.scheduled_spec_decode_tokens["d"+str(i)]==[0,1,2,3]
      new={rid:n for rid,n in out.num_scheduled_tokens.items() if rid.startswith("w")}
      if coordinated and quota>=0:assert len(new)<=quota
      if coordinated and quota==4:
       expected=min(4,w,32-d)
       assert len(new)==expected
       assert all(n==4100 for n in new.values())
      assert all(0<n<=4100 for n in new.values())
      partial4100+=sum(n<4100 for n in new.values())
      touched={x[0] for x in h.kv_cache_manager.calls}
      assert all(r.request_id not in touched and r.num_computed_tokens==0 for r in h.waiting)
      assert all(r.num_in_flight_tokens==out.num_scheduled_tokens[r.request_id]
                 for r in h.running if r.request_id in out.num_scheduled_tokens)
      assert all(n==0 for _,n in h.kv_cache_manager.hits)
      cases+=1
# Existing <=4096 whole gate retained; 4100 chunkability intentionally not changed.
tails=0
for query in (1,4,5,6,16,1024,4095,4096,4097,4100,4352,17152,17153,32768):
 for slots in (0,4):
  h=make(0,0,-1,draft_slots=slots)
  req=Req("p",0,query,prompt=query);h.running=[req];h.requests={"p":req}
  out=schedule(h)
  assert 0<out.total_num_scheduled_tokens<=17152
  if 5<query<=4096:assert out.num_scheduled_tokens["p"]==query
  assert out.total_num_scheduled_tokens+slots*len(out.num_scheduled_tokens)<=17152
  tails+=1
for streaming in (0,1,2,4):
 h=make(28,4,4,streaming=streaming);out=schedule(h)
 assert len(h.running)+streaming<=32
 assert sum(k.startswith("w") for k in out.num_scheduled_tokens)<=4-streaming
for pause in (Pause.PAUSED_ALL,Pause.PAUSED_NEW):
 h=make(8,4,4);h._pause_state=pause;out=schedule(h)
 if pause==Pause.PAUSED_ALL:assert out.total_num_scheduled_tokens==0
 else:assert all(k.startswith("d") for k in out.num_scheduled_tokens)
h=make(0,4,4);h.kv_cache_manager.fail_on.add("w0")
assert schedule(h).total_num_scheduled_tokens==0 and len(h.waiting)==4

# B4 defaults reach 4 while selected min-positive fairness and 30s age stay intact.
policycases=0
for waits in __import__("itertools").product(range(5),repeat=4):
 snaps=[Snapshot(0,16,w) for w in waits]
 for rank in range(4):
  q=admission_quota(snaps,rank)
  pos=[w for w in waits if w>0]
  assert q==(min(pos) if waits[rank] and pos else 0)
  policycases+=1
 d=choose_cohort(snaps,1,pending_since=1,now_ns=1,max_wait_ns=30000000000)
 if all(w==4 for w in waits):assert d.allow and d.reason=="all_ranks_ready"
 if any(0<w<4 for w in waits) and not all(w==4 for w in waits):assert not d.allow
assert choose_cohort([Snapshot(0,16,4)]*4,1,1,30000000000,1).allow
assert not choose_cohort([Snapshot(0,16,2)]*4,1,1,30000000000,1).allow
assert choose_cohort([Snapshot(1,16,2)]+[Snapshot(0,16,2)]*3,1,1,30000000000,1).allow
for q in (0,1,2,3,4):
 assert policy.admissible_snapshot(0,28,q,0,32).waiting==q

raggedcases=0
for counts in [(n,n,n,n) for n in (0,1,2,4,5,32,128,159,160,161,255,256,257,8576,17151,17152)]+[
 (17152,17151,16540,160),(17152,160,160,160),(0,17152,17152,17152),(1,17152,160,160),
 (16540,16540,16540,16540),(17152,17152,17152,17152)]:
 p=ragged_policy.plan(counts,2)
 assert p.enabled==(min(counts)>=2 and max(counts)>160)
 if p.enabled:
  assert len(p.lanes)==2
  assert all(sum(l[r] for l in p.lanes)==counts[r] for r in range(4))
  assert all(0<n<=8576 for l in p.lanes for n in l)
  assert all(sum(l)<=34304 for l in p.lanes)
 assert sum(counts)<=68608
 raggedcases+=1
for counts in [(17153,1,1,1),(-1,1,1,1),(1,2,3)]:
 try:ragged_policy.plan(counts,2)
 except ValueError:pass
 else:raise AssertionError("ragged out of capacity accepted")
for n in range(0,350):
 m=mixed_policy.decide([n]*4,enabled=True,num_ubatches=2,threshold=256)
 assert m.split==(n>=256)
assert not mixed_policy.decide([17152,160,160,160],enabled=True,num_ubatches=2,threshold=256).split
assert not mixed_policy.decide([0,17152,17152,17152],enabled=True,num_ubatches=2,threshold=256).split

from mixed_packet_20261114 import policy as packet_policy,overlay as packet_overlay
from balanced_k4_packet_20261115 import mixed_overlay as final_packet
assert packet_policy.mixed_counts([17152]*4)
assert not packet_policy.mixed_counts([17153]*4)
assert packet_policy.MAX_GLOBAL_ROWS==packet_overlay.MAX_GLOBAL_ROWS==final_packet.MAX_GLOBAL_ROWS==68608
assert packet_policy.MAX_LOCAL_ROWS==17152
# Actual selected binding body with inert import surfaces.
struct=S();ragext=S()
structmod=ModuleType("structural_combo_20261114");structmod.extension=struct
ragmod=ModuleType("ragged_pipeline_20261114");ragmod.extension=ragext
packetmod=ModuleType("mixed_packet_20261114");packetmod.policy=packet_policy;packetmod.overlay=packet_overlay
with patch.dict(sys.modules,{"structural_combo_20261114":structmod,"ragged_pipeline_20261114":ragmod,
                            "mixed_packet_20261114":packetmod}):
 bound=binding.install()
assert bound["capacity"]==17152 and bound["speculative_tokens"]==4 and bound["decode_max_rows"]==160
assert packet_policy.MAX_LOCAL_ROWS==17152 and packet_overlay.MAX_GLOBAL_ROWS==68608
assert struct.varlen is overlay and struct.install_mixed is mixed_overlay.install_worker
assert ragext.overlay is ragged_overlay

# Real scheduler module import on inert Async superclass; compiled initializer executes.
class NativeScheduler: schedule=fns["native"]
class NativeAsyncScheduler(NativeScheduler):
 def __init__(self,*a,**kw):
  self.vllm_config=cfg
  self.max_num_scheduled_tokens=cfg.scheduler_config.max_num_batched_tokens
  self.max_num_active_reqs=cfg.scheduler_config.max_num_seqs
modules={n:ModuleType(n) for n in ["vllm","vllm.v1","vllm.v1.core","vllm.v1.core.sched",
 "vllm.v1.core.sched.scheduler","vllm.v1.core.sched.async_scheduler"]}
modules["vllm.v1.core.sched.scheduler"].Scheduler=NativeScheduler
modules["vllm.v1.core.sched.async_scheduler"].AsyncScheduler=NativeAsyncScheduler
with patch.dict(sys.modules,modules):
 from prefill_batch.scheduler import PrefillBatchScheduler
 from balanced_k4_20261115 import base_scheduler
 from cohort_window.coordinator import ExtendedCohortCoordinator
 assert base_scheduler.eligible is overlay.eligible
 assert base_scheduler.SharedCoordinator is ExtendedCohortCoordinator
 assert issubclass(PrefillBatchScheduler,NativeAsyncScheduler)
 assert PrefillBatchScheduler.schedule.__code__.co_code==baseline_schedule.__code__.co_code
 # Exact original transformed source includes <=4096; no 4352 whole gate.
 source_text,_=source.transformed()
 assert source_text.count("5 < num_new_tokens <= 4096")==2 and "4352" not in source_text
 with tempfile.TemporaryDirectory(prefix="cpu-coord-",dir=HERE) as td:
  oldroot=base_scheduler.Path
  class SafePath:
   def __new__(cls,p):
    if Path(p)==profile.HERE.parents[2]/"runtime/cache":return Path(td).parent
    return Path(p)
  with patch.object(base_scheduler,"Path",SafePath),patch.object(base_scheduler,"install",lambda:None),patch.dict(os.environ,{
       "TASK3_PHASE_COORD":"1","TASK3_PHASE_RUN_DIR":td,"TASK3_PHASE_POLICY":"wall_cohort",
       "TASK3_PHASE_MAX_WAIT_MS":"10000","SYN_COHORT_MAX_WAIT_MS":"30000","TASK3_PHASE_TIMEOUT_MS":"2"}):
   obj=PrefillBatchScheduler()
   assert obj._task3_phase_client.max_wait_ns==30000000000
   fallback=obj._task3_phase_client.exchange(0,0,Snapshot(0,16,4))
   assert fallback.allow and not fallback.coordinated and fallback.prefill_quota==-1
   obj._task3_phase_client.close()
   cfg.scheduler_config.max_num_batched_tokens=8576
   try:PrefillBatchScheduler()
   except RuntimeError:pass
   else:raise AssertionError("old budget accepted by initializer")
   finally:cfg.scheduler_config.max_num_batched_tokens=17152
assert profile.assert_bindings()

# Method and function transformations reject missing and excess anchor matches.
for module,name,cls in [(overlay,"eligible",None),(base_scheduler,"__init__","WholePrefillScheduler")]:
 old=getattr(getattr(module,cls) if cls else module,name)
 try:profile.compile_exact(module,name,[("not-present", "mutated",1)],cls=cls)
 except RuntimeError:pass
 else:raise AssertionError("source anchor drift accepted")
 assert getattr(getattr(module,cls) if cls else module,name) is old
# Source manifest drift rejected without touching any real source.
original_manifest=profile.verify_sources
with patch.object(profile.Path,"read_bytes",lambda self:b"invalid-source"):
 try:profile.verify_sources()
 except RuntimeError:pass
 else:raise AssertionError("source digest drift accepted")
assert profile.verify_sources()==original_manifest()

# Four real CPU coordinator processes: B4 full release, deferred B2, aged fairness.
import multiprocessing as mp,time,struct
from balanced_k4_20261115.coordinator import HEADER,MAGIC
def coordinator_child(directory,rank,waiting,barrier,queue):
    try:
        os.environ["SYN_COHORT_MAX_WAIT_MS"]="30000"
        c=ExtendedCohortCoordinator(directory,rank,timeout_ms=1000,
                policy="wall_cohort",max_wait_ms=10000)
        barrier.wait(timeout=15)
        result=c.exchange(0,0,Snapshot(0,16,waiting))
        queue.put((rank,result.allow,result.coordinated,result.prefill_quota,result.reason))
        c.close()
    except BaseException as exc:
        queue.put(("error",rank,repr(exc)))
context=mp.get_context("fork")
transactions=0
for waiting,aged,expected_allow,expected_quota in [
 ((4,4,4,4),False,True,4),((2,2,2,2),False,False,0),
 ((4,2,3,4),True,True,2),((0,0,0,0),False,False,0)]:
    with tempfile.TemporaryDirectory(prefix="cpu-fourrank-",dir=HERE) as td:
        with patch.dict(os.environ,{"SYN_COHORT_MAX_WAIT_MS":"30000"}):
            c=ExtendedCohortCoordinator(td,0,timeout_ms=1000,policy="wall_cohort",max_wait_ms=10000)
        if aged:
            HEADER.pack_into(c.mem,0,c.magic,4,64,0,-1,time.monotonic_ns()-31000000000)
        c.close()
        barrier=context.Barrier(4);queue=context.Queue()
        children=[context.Process(target=coordinator_child,args=(td,r,waiting[r],barrier,queue)) for r in range(4)]
        for child in children:child.start()
        rows=[queue.get(timeout=20) for _ in children]
        for child in children:
            child.join(timeout=20)
            assert child.exitcode==0
        assert all(row[0]!="error" for row in rows),rows
        assert len({row[0] for row in rows})==4
        assert all(row[1:4]==(expected_allow,True,expected_quota) for row in rows),rows
        transactions+=1

# Native DSpark default extra drafting slots is 0; test both actual0/conservative4 above.
sn=ast.parse((V/"v1/worker/gpu/spec_decode/speculator_config.py").read_text())
node=next(n for n in next(n for n in sn.body if isinstance(n,ast.ClassDef) and n.name=="SpeculatorConfig").body
          if isinstance(n,ast.FunctionDef) and n.name=="max_num_new_slots_for_drafting")
assert isinstance(node.body[-1],ast.Return) and ast.literal_eval(node.body[-1].value)==0
for rel,cls in [("dspark/config.py","DSparkSpeculatorConfig"),("dflash/config.py","DFlashSpeculatorConfig")]:
 tree=ast.parse((V/"v1/worker/gpu/spec_decode"/rel).read_text())
 body=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls).body
 assert not any(isinstance(n,ast.FunctionDef) and n.name=="max_num_new_slots_for_drafting" for n in body)

# Actual wrapped gather installer receives 68608 before first pool creation; cache and order gates.
from workspace_reuse_20261114 import moe_gather
rec=[]
def fake_native(*,max_rows,max_cached_bytes):
 rec.append((max_rows,max_cached_bytes))
 return dict(rows=max_rows,cache=max_cached_bytes)
dummy=S(_installed=False,_pool=None)
wrapped=profile.make_gather_installer(fake_native,dummy)
assert wrapped()["rows"]==68608 and rec==[(68608,1024**3)]
try:wrapped(max_rows=68608)
except RuntimeError:pass
else:raise AssertionError("unexpected original gather call accepted")
oldcalls=profile._GATHER_CALLS[:]
profile._GATHER_CALLS.clear()
dummy._installed=True
try:profile.make_gather_installer(fake_native,dummy)()
except RuntimeError:pass
else:raise AssertionError("late gather install accepted")
profile._GATHER_CALLS[:]=oldcalls
profile._GATHER_CALLS.clear()
calls=[]
parent=ModuleType("balanced_k4_packet_20261115.extension")
class Parent:
 def init_worker_extension(self):
  assert profile.assert_bindings()
  calls.append("parent_after_bindings")
  # Simulate only allocation-free selected install signature through real wrapper.
  original=moe_gather.install
  bare=original.__wrapped__
  original.__wrapped__=bare
  dummy=S(_installed=False,_pool=None)
  local=profile.make_gather_installer(fake_native,dummy)
  local(max_rows=32768,max_cached_bytes=1024**3)
parent.BalancedK4PacketWorkerExtension=Parent
with patch.dict(sys.modules,{"balanced_k4_packet_20261115.extension":parent}):
 from prefill_batch.extension import PrefillBatchWorkerExtension
 obj=PrefillBatchWorkerExtension();obj.init_worker_extension()
 assert calls==["parent_after_bindings"] and obj.prefill_batch_status()["gather_installations"][-1]["installed_rows"]==68608

original=json.loads((ROOT/"records/original-source-manifest.json").read_text())
for row in original["files"]:
 assert hashlib.sha256((ROOT/row["file"]).read_bytes()).hexdigest()==row["sha256"]
assert not torch.cuda.is_initialized()
result=dict(passed=True,CPU_only=True,GPU_qualified=False,cuda_initialized=False,
 config_negative_cases=rejects,actual_native_schedule_cases=cases,tail_cases=tails,
 cartesian_quota_rank_cases=policycases,ragged_vectors=raggedcases,four_process_coordinator_transactions=transactions,
 observed_native_partial4100_without_quota_limit=partial4100,actual_extra_draft_slots=0,
 tested_extra_draft_slot_budgets=[0,4],actual_scheduler_initializer_executed=True,
 original_native_schedule_math_preserved=True,whole_threshold4096_retained=True,
 min_positive_quota_preserved=True,original_decode_query_bound5_and_rows160=True,
 imported_by_value_eligible_and_ragged_alias_checked=True,parent_wrapper_order_checked=True,
 bounded30s_timeout_native_fallback=True,gather_capacity68608_cache1GiB_checked=True,
 source_drift_rejected=True,original_source_files_unchanged=len(original["files"]),
 state=profile.status(),source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")})
with (HERE/"cpu-evidence-pathfix.json").open("x") as f:json.dump(result,f,indent=2)
print(json.dumps({k:v for k,v in result.items() if k not in ("state","source_hashes")},indent=2))
