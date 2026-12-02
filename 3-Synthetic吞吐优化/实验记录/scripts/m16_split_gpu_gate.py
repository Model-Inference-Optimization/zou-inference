"""Four GPU C64 packet CTA gate. No model weights; no service management."""
from pathlib import Path
from types import SimpleNamespace
from datetime import timedelta
import sys,os,json,gc,time,hashlib,statistics,traceback
B=Path("/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127")
P=B/"runtime/patches"
sys.path[:0]=[str(P),str(P/"agrs_fp8_research"),str(P/"b12x_research"),str(P/"b12x_research/fusion_research"),str(P/"b12x_research/planner_research")]
from balanced_k4_packet_20261115 import gpu_gate as g
from packed_fp8_transport_research.fused import gpu_chain_gate as old
from packed_fp8_transport_research.fused.project_gate_contracts import numerical,PROJECT_LIMITS
assert os.environ["CUDA_VISIBLE_DEVICES"]=="0,1,2,3"
assert int(os.environ["WORLD_SIZE"])==int(os.environ["LOCAL_WORLD_SIZE"])==4
rank=int(os.environ["RANK"]);local=int(os.environ["LOCAL_RANK"])
O=B/"results/m16-split-gate-001";O.mkdir(exist_ok=True)
base=old.load_base();ev=base.Evidence(O,rank);helper=base.import_helpers();rt=None
def report(x):ev.emit("cap",**x)
try:
 rt=helper.import_runtime(SimpleNamespace(),rank,local);t=rt.torch;device=t.device("cuda",local)
 with rt.set_current_vllm_config(rt.config):
  rt.init_distributed_environment(world_size=4,rank=rank,local_rank=local,timeout=timedelta(seconds=180))
  rt.initialize_model_parallel(backend="nccl");rt.current_stream()
  from vllm.v1.worker.workspace import init_workspace_manager
  from vllm.model_executor.layers.fused_moe.activation import MoEActivation
  from b12x.moe import fused_moe
  init_workspace_manager(device,num_ubatches=1,num_lanes=2)
  overlay=helper.load_overlay();overlay.install()
  import b12x_ep_adapter_v2 as adapter
  import ownership_planner,fusion_entry,task3_b12x_global_model_integration,entry,source_quant
  from packed_fp8_transport_research.fused import source_quant_packet as producer,consumer_entry as consumer,packet_impl
  from packed_fp8_transport_research.fused.packet_layout import PacketLayout
  from c64_packet_grid.runtime import with_capture_cap
  os.environ.update(TASK3_ENABLE_B12X_EP_RESEARCH="1",TASK3_B12X_EP_FUSED_MAP="1",TASK3_AGRS_FP8_RESEARCH="1")
  adapter.install();ownership_planner.install_on_expert_class(adapter.Task3B12xEPExpertsV2,global_experts=256,strategy="ownership")
  task3_b12x_global_model_integration.install();entry.install()
  prepared=base.make_weights(t,fused_moe,device,rank)
  mapping=t.full((256,),-1,dtype=t.int32,device=device)
  mapping[t.arange(rank,256,4,device=device)]=t.arange(64,dtype=t.int32,device=device)
  experts=adapter.make_numerical_test_experts(prepared,mapping,topk=6);experts.__class__=entry.experts_class()
  pf=rt.MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=4);reducer=rt.TopKWeightAndReduceNoOP();activation=MoEActivation.SILU
  from materialized_fc1_regquant_20261115.integration import install_factory
  fc1=install_factory(SimpleNamespace(model_runner=SimpleNamespace(model=None,cudagraph_manager=None)))
  from c64_m16_split import integration as split_integration
  split_integration.verify_sources()
  from c64_m16_split import packet_impl as split_impl
  original_execute=packet_impl.run_prequant
  split_integration._ORIGINAL_EXECUTE=original_execute
  witnesses=[]
  original_compile=split_impl.b12x_compile
  def compile_witness(func,*args,**kwargs):
   k=getattr(func,'_kernel',None)
   if k is not None:
    row={'ordinary_m16':bool(getattr(k,'c64_m16_plain_split',False)),
     'external_fc1':bool(getattr(k,'external_materialized_fc1',False)),
     'external_fc2':bool(getattr(k,'external_materialized_fc2',False)),
     'fc1_m':getattr(getattr(k,'materialized_phase1_kernel',None),'source_tile_m',None),
     'fc2_m':getattr(getattr(k,'materialized_phase2_kernel',None),'source_tile_m',None)}
    assert row['ordinary_m16'] and row['external_fc1'] and row['external_fc2'] and row['fc1_m']==row['fc2_m']==16,row
    witnesses.append(row)
   return original_compile(func,*args,**kwargs)
  split_impl.b12x_compile=compile_witness
  original=packet_impl._get_dynamic_kernel
  def check(stage,fn):return helper.coordinated_check(rt,ev,stage,fn)
  records=[]
  for rows in [320,256]:
   counts=(rows//4,)*4
   for dtype in (t.int32,t.int64):
    chain=g.GateChain(rt,helper,overlay,entry,source_quant,producer,consumer,PacketLayout,experts,pf,prepared,mapping,reducer,activation,counts,dtype)
    inputs=g.make_inputs(base,t,device,counts,rank,1000+rows,"random",dtype)
    source_quant.warmup();producer.warmup(4096,6,chain.layout.id_bytes)
    with t.inference_mode():
     for _ in range(3):chain.run("fused",inputs)
     t.cuda.synchronize()
     graphs={};outputs={};events=[]
     for cap in [0,1]:
      packet_impl.run_prequant=original_execute if cap==0 else split_impl.run_prequant
      for _ in range(2):chain.run("fused",inputs)
      t.cuda.synchronize()
      graph=t.cuda.CUDAGraph()
      with t.cuda.graph(graph,stream=rt.current_stream()):outputs[cap]=chain.run("fused",inputs)
      graphs[cap]=graph
     packet_impl.run_prequant=original_execute
     if not witnesses or not split_impl._C64_COUNTS.get("selected_python_calls_not_graph_replays",0):raise RuntimeError("M16 split did not compile/execute")
     events.extend(witnesses)
     comparisons=[]
     for group in range(2):
      for route in ["random","rotating","rank0_only","one_active"]:
       fresh=g.make_inputs(base,t,device,counts,rank,5000+rows+group*137+["random","rotating","rank0_only","one_active"].index(route)*31,route,dtype)
       g.copy_inputs(inputs,fresh)
       expected=g.expected_fields(rt,chain,inputs)
       samples={cap:[] for cap in graphs}
       for rep in range(3):
        for cap in ([0,1] if rep%2==0 else [1,0]):
         graphs[cap].replay()
         sample=check(str((rows,str(dtype),group,route,rep,cap)),lambda cap=cap:g.snapshot(t,outputs[cap],chain.layout,expected,rank,route))
         samples[cap].append(sample)
       def compare():
        results=[]
        for cap,ss in samples.items():
         for i in range(3):
          for j in range(i):
           results.append({"kind":"self","cap":cap,"lanes":g.check_pair(t,ss[i],ss[j])})
         if cap!=0:
          for a in samples[0]:
           for c in ss:results.append({"kind":"cross","cap":cap,"lanes":g.check_pair(t,a,c)})
        return results
       checks=check("numerics"+str((rows,str(dtype),group,route)),compare)
       comparisons.extend(checks)
       ev.emit("case_numerics",rows=rows,dtype=str(dtype),group=group,route=route,checks=checks)
     fresh=g.make_inputs(base,t,device,counts,rank,9000+rows,"random",dtype);g.copy_inputs(inputs,fresh);t.cuda.synchronize()
     timings={cap:[] for cap in graphs}
     for round_ in range(6):
      for cap in ([0,1] if round_%2==0 else [1,0]):
       rt.dist.barrier(group=rt.get_dp_group().cpu_group)
       for _ in range(3):graphs[cap].replay()
       start,end=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
       start.record()
       for _ in range(20):graphs[cap].replay()
       end.record();end.synchronize()
       timings[cap].append(start.elapsed_time(end)/20)
     rec={"rank":rank,"rows":rows,"dtype":str(dtype),"events":events,"timings_ms_two_lanes":timings,"checks_passed":True,"comparisons":len(comparisons)}
     ev.emit("shape_pass",**rec);records.append(rec)
     del samples,expected,graphs,outputs,inputs,chain,fresh
     gc.collect();rt.dist.barrier(group=rt.get_dp_group().cpu_group)
  all_records=[None]*4;rt.dist.all_gather_object(all_records,records,group=rt.get_dp_group().cpu_group)
  if rank==0:
   with (O/"summary.json").open("x") as f:json.dump({"passed":True,"screen_only":True,"independent_oracle_pending":True,"physical_gpus":[0,1,2,3],"project_limits":PROJECT_LIMITS,"records_by_rank":all_records,"model_quality_established":False,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},f,indent=2)
  ev.emit("complete",passed=True)
except BaseException:
 ev.emit("failure",traceback=traceback.format_exc());raise
finally:
 if rt is not None:rt.destroy_model_parallel();rt.destroy_distributed_environment()
 ev.handle.close()
