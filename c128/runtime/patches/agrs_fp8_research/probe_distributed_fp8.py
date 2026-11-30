"""Real four-rank NaiveDPEP -> FP8 AgRs -> PrequantExperts -> BF16 RS.

No GPU imports for --cpu-check/--help. Requires a coordinator-scheduled idle
4,5,6,7 allocation. Synthetic official-format local expert weights; no server.
"""
from __future__ import annotations
import argparse, ast, hashlib, importlib.util, json, os, socket, statistics, subprocess, sys, time, traceback
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
DEFAULT_SIZES="32,32,32,32;128,128,128,128;3,17,65,0;0,3,17,65;1,0,3,0"

def parse_sizes(value):
    result=[]
    for block in value.split(";"):
        counts=tuple(int(n) for n in block.split(","))
        if len(counts)!=4 or min(counts)<0 or sum(counts)<=0:raise ValueError("Require four nonnegative sizes with nonzero sum")
        result.append(counts)
    return result

def transport_bytes(counts,rank,fp8,hidden=4096,topk=6):
    # Actual NCCL API tensor operands, not a claim about physical PCIe wire
    # bytes or NCCL algorithm amplification. all_gatherv performs no padding.
    per_row={"activation":hidden*(1 if fp8 else 2),"weights":topk*4,"ids":topk*4,"scales":hidden//32 if fp8 else 0}
    return {"local_input_bytes":{k:counts[rank]*v for k,v in per_row.items()},"global_output_bytes_per_rank":{k:sum(counts)*v for k,v in per_row.items()},"local_total_bytes":counts[rank]*sum(per_row.values()),"global_total_bytes_per_rank":sum(counts)*sum(per_row.values()),"scope":"actual collective operands; excludes NCCL protocol/algorithm overhead; no padding"}

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu-check",action="store_true")
    p.add_argument("--run-gpu",action="store_true")
    p.add_argument("--sizes",default=DEFAULT_SIZES)
    p.add_argument("--mode",choices=("eager","graph","both"),default="both")
    p.add_argument("--rounds",type=int,default=10)
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--graph-replays",type=int,default=3)
    p.add_argument("--timeout-seconds",type=int,default=240)
    p.add_argument("--output-dir",type=Path)
    return p

def cpu_check(args):
    matrix=parse_sizes(args.sizes)
    for p in ROOT.glob("*.py"):ast.parse(p.read_text())
    for bad in ("0,0,0,0","1,2,3","-1,2,3,4"):
        try:parse_sizes(bad)
        except ValueError:pass
        else:raise AssertionError(bad)
    native=transport_bytes((32,32,32,32),0,False)
    fp8=transport_bytes((32,32,32,32),0,True)
    assert native["local_total_bytes"]==32*(8192+48)
    assert fp8["local_total_bytes"]==32*(4096+128+48)
    assert transport_bytes((0,3,17,65),0,True)["local_total_bytes"]==0
    tree=ast.parse(Path(__file__).read_text())
    calls=[n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)]
    assert "prepare" in calls and "apply" in calls and "finalize" in calls
    assert "all_gather_into_tensor" not in calls and "reduce_scatter_tensor" not in calls
    assert "torch" not in sys.modules
    result={"status":"distributed_harness_cpu_contract_passed","cuda_initialized":False,"cases":matrix,"chain":"actual installed prepare closure -> real AgRs dispatch -> actual PrequantExperts.apply -> original NaiveDPEP.finalize/BF16 RS","native_bytes":native,"fp8_bytes":fp8,"source_quantization":"local rows only, before actual AG","micro_fallback":"actual prepare semantic gate + BF16 v2 apply"}
    print(json.dumps(result))
    return result

class Evidence:
    def __init__(self,path,rank):
        path.mkdir(parents=True,exist_ok=True);self.path=path;self.rank=rank
        self.handle=(path/f"rank{rank}.jsonl").open("x",buffering=1)
    def emit(self,event,**data):
        item={"rank":self.rank,"event":event,**data}
        self.handle.write(json.dumps(item,default=str)+"\n")
        if self.rank==0:print(json.dumps(item,default=str),flush=True)

class Probe:
    """Observe and time real operations, without replacing their transport."""
    def __init__(self,t,rank):self.t=t;self.rank=rank;self.active=None
    def event_pair(self):return self.t.cuda.Event(enable_timing=True),self.t.cuda.Event(enable_timing=True)
    def timed(self,name,fn,*args,**kwargs):
        state=self.active
        if state is None or not state["instrument"]:return fn(*args,**kwargs)
        begin,end=self.event_pair();begin.record();result=fn(*args,**kwargs);end.record()
        state["events"].setdefault(name,[]).append((begin,end))
        return result
    def quantizer(self,native):
        def quantize(a):
            if self.active is not None:self.active["quant_local_rows"].append(int(a.shape[0]))
            return self.timed("quant_local_ms",native,a)
        return quantize
    def dispatch(self,native):
        def dispatch(a,weights,ids,*args,**kwargs):
            extras=kwargs.get("extra_tensors") or []
            tensors=[a,weights,ids,*extras]
            if self.active is not None:
                self.active["dispatch"].append({"dtypes":[str(x.dtype) for x in tensors],"shapes":[list(x.shape) for x in tensors],"actual_local_input_bytes":[x.numel()*x.element_size() for x in tensors]})
            return self.timed("ag_ms",native,a,weights,ids,*args,**kwargs)
        return dispatch
    def start(self,kind,instrument=True):
        self.active={"kind":kind,"instrument":instrument,"events":{},"quant_local_rows":[],"dispatch":[]}
        return self.active
    def finish(self,state):
        result={k:sum(b.elapsed_time(e) for b,e in pairs) for k,pairs in state["events"].items()}
        result.setdefault("quant_local_ms",0.0)
        result.update(quant_local_rows=state["quant_local_rows"],dispatch=state["dispatch"])
        return result

def import_helpers():
    path=ROOT.parent/"agrs_async_nightly/cuda_microbench.py"
    spec=importlib.util.spec_from_file_location("task3_fp8_native_rt_helpers",path)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod

def metrics(t,ref,out):
    if ref.numel()==0:return {"finite":True,"relative_l2":0.0,"cosine":1.0,"empty_rank":True}
    a,b=ref.float(),out.float();zero=not t.count_nonzero(a).item() and not t.count_nonzero(b).item()
    return {"finite":bool(t.isfinite(b).all()),"relative_l2":float((a-b).norm()/a.norm().clamp_min(1e-8)),"cosine":1.0 if zero else float(t.nn.functional.cosine_similarity(a.flatten(),b.flatten(),dim=0))}

def assert_metrics(result):
    assert result["finite"] and result["relative_l2"]<=.03 and result["cosine"]>=.999,result

def summarize(values):
    mean=statistics.mean(values)
    return {"median":statistics.median(values),"mean":mean,"cv":statistics.pstdev(values)/mean if mean else 0.0,"samples":values}

def make_weights(t,fused,device,rank):
    E,H,I=64,4096,2048;t.manual_seed(17071+rank)
    w1=t.randint(0,256,(E,2*I,H//2),dtype=t.uint8,device=device)
    w2=t.randint(0,256,(E,H,I//2),dtype=t.uint8,device=device)
    for w in (w1,w2):
        m=w&0x77;n=(m|m>>1|m>>2)&0x11;w.bitwise_and_(0x77|(n<<3))
    ones=t.ones(E,device=device)
    plan=fused.plan_weights(quant_modes="w4a8_mx",source_format="fp4_e8m0_k32",activation="silu",params_dtype=t.bfloat16,num_experts=E,hidden_size=H,intermediate_size=I,w13_layout="w31")
    return fused.prepare_weights(plan=plan,w1_fp4=w1,w2_fp4=w2,w1_blockscale=t.full((E,2*I,H//32),120,dtype=t.uint8,device=device),w2_blockscale=t.full((E,H,I//32),120,dtype=t.uint8,device=device),w1_global_scale=ones,w2_global_scale=ones,a1_gscale=ones,a2_gscale=ones,params_dtype=t.bfloat16)

def make_inputs(t,device,counts,rank,seed):
    g=t.Generator(device="cpu").manual_seed(seed+rank)
    n=counts[rank];a=(t.randn((n,4096),generator=g)*.25).to(device,t.bfloat16)
    ids=t.rand((n,256),generator=g).topk(6,dim=-1).indices.to(device,t.int32)
    weights=t.rand((n,6),generator=g).to(device);weights/=weights.sum(-1,keepdim=True)
    return a,weights,ids

def main():
    args=parser().parse_args()
    if args.cpu_check:cpu_check(args);return
    counts_matrix=parse_sizes(args.sizes)
    if not args.run_gpu or os.environ.get("CUDA_VISIBLE_DEVICES")!="4,5,6,7":raise SystemExit("Explicit --run-gpu and CUDA_VISIBLE_DEVICES=4,5,6,7 required")
    if int(os.environ.get("WORLD_SIZE","0"))!=4 or int(os.environ.get("LOCAL_WORLD_SIZE","0"))!=4:raise SystemExit("Use single-node torchrun --nproc-per-node=4")
    if min(args.rounds,args.warmup,args.graph_replays)<1:raise ValueError("positive iterations required")
    if args.output_dir is None or not args.output_dir.resolve().is_relative_to(ROOT):raise ValueError("New output-dir must be inside the isolated FP8 patch directory")
    rank,local_rank=int(os.environ["RANK"]),int(os.environ["LOCAL_RANK"])
    ev=Evidence(args.output_dir,rank);rt=None
    try:
        sys.path[:0]=[str(ROOT),str(ROOT.parent/"b12x_research"),str(ROOT.parent/"b12x_research/fusion_research"),str(ROOT.parent/"b12x_research/planner_research")]
        helper=import_helpers();rt=helper.import_runtime(args,rank,local_rank)
        t=rt.torch;device=t.device("cuda",local_rank)
        with rt.set_current_vllm_config(rt.config):
            rt.init_distributed_environment(world_size=4,rank=rank,local_rank=local_rank,timeout=timedelta(seconds=args.timeout_seconds))
            rt.initialize_model_parallel(backend="nccl");rt.current_stream()
            from vllm.v1.worker.workspace import init_workspace_manager
            init_workspace_manager(device,num_ubatches=1)
            from b12x.moe import fused_moe
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation
            import b12x_ep_adapter_v2 as adapter
            import ownership_planner,fusion_entry,task3_b12x_global_model_integration,entry,source_quant
            os.environ["TASK3_ENABLE_B12X_EP_RESEARCH"]="1"
            os.environ["TASK3_B12X_EP_FUSED_MAP"]="1"
            os.environ["TASK3_AGRS_FP8_RESEARCH"]="1"
            adapter.install()
            ownership_planner.install_on_expert_class(adapter.Task3B12xEPExpertsV2,global_experts=256,strategy="ownership")
            task3_b12x_global_model_integration.install()
            original_prepare=rt.MoEPrepareAndFinalizeNaiveDPEPModular.prepare
            original_finalize=rt.MoEPrepareAndFinalizeNaiveDPEPModular.finalize
            probe=Probe(t,rank)
            source_quant.quantize=probe.quantizer(source_quant.quantize)
            entry.install()
            assert rt.MoEPrepareAndFinalizeNaiveDPEPModular.finalize is original_finalize
            group=rt.get_ep_group();group.dispatch=probe.dispatch(group.dispatch)
            prepared=make_weights(t,fused_moe,device,rank)
            mapping=t.full((256,),-1,dtype=t.int32,device=device)
            mapping[t.arange(rank,256,4,device=device)]=t.arange(64,dtype=t.int32,device=device)
            baseline=adapter.make_numerical_test_experts(prepared,mapping,topk=6)
            candidate=adapter.make_numerical_test_experts(prepared,mapping,topk=6)
            candidate.__class__=entry.experts_class()
            pf=rt.MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=4)
            reducer=rt.TopKWeightAndReduceNoOP();activation=MoEActivation.SILU
            empty=t.empty(0,dtype=t.uint8,device=device)
            ev.emit("initialized",geometry={"E":256,"local_E":64,"H":4096,"I":2048,"topk":6},chain="real prepare/dispatch/PrequantExperts.apply/original finalize",manager=type(group.device_communicator.all2all_manager).__name__,sources=entry.verify_sources(),fullmodel_score=None)
            records=[]
            for case_index,counts in enumerate(counts_matrix):
                total=sum(counts);inputs=make_inputs(t,device,counts,rank,7300+case_index*100)
                buffers={}
                for kind,experts in (("native",baseline),("fp8",candidate)):
                    plan=experts._plan(tokens=total,topk=6,activation=activation,apply_router_weight_on_input=False)
                    shapes=experts.workspace_shapes(total,4096,4096,6,256,64,None,activation)
                    with helper.sizes_context(rt,counts):
                        partial=pf.allocate_fused_expert_output((total,4096),t.bfloat16,device,reducer)
                    if partial is None:partial=t.empty((total,4096),dtype=t.bfloat16,device=device)
                    buffers[kind]=SimpleNamespace(experts=experts,plan=plan,workspace13=t.empty(shapes[0],dtype=t.bfloat16,device=device),workspace2=t.empty(shapes[1],dtype=t.bfloat16,device=device),partial=partial,output=t.empty((counts[rank],4096),dtype=t.bfloat16,device=device))
                expected_fp8=entry.dispatch_uses_fp8(mapping,total)
                assert expected_fp8==(buffers["fp8"].plan.launch_plan.implementation=="dynamic")
                def chain(kind,instrument=True):
                    state=probe.start(kind,instrument);b=buffers[kind]
                    with helper.sizes_context(rt,counts):
                        if kind=="native":result=original_prepare(pf,*inputs,256,mapping,False,baseline.quant_config,True)
                        else:result=pf.prepare(*inputs,256,mapping,False,candidate.quant_config,defer_input_quant=True)
                        a,scales,meta,ids,weights=result
                        if kind=="fp8":
                            assert a.dtype==(t.uint8 if expected_fp8 else t.bfloat16)
                            assert (scales is not None)==expected_fp8
                        probe.timed("moe_ms",b.experts.apply,b.partial,a,empty,empty,weights,ids,activation,256,mapping,scales,None,b.workspace13,b.workspace2,meta,False)
                        probe.timed("rs_ms",pf.finalize,b.output,b.partial,weights,ids,False,reducer)
                    probe.active=None
                    return b.output,state
                with t.inference_mode():
                    for _ in range(args.warmup):chain("native",False);chain("fp8",False)
                    t.cuda.synchronize()
                    checks={};timings={"native":[],"fp8":[]}
                    for round_ in range(args.rounds):
                        measured={}
                        # Alternate ordering to avoid always granting one path
                        # warmer kernels or later GPU clocks.
                        for kind in (("native","fp8") if round_%2==0 else ("fp8","native")):
                            start=time.perf_counter();out,state=chain(kind);t.cuda.synchronize()
                            elapsed=(time.perf_counter()-start)*1000
                            sample=probe.finish(state);sample["full_chain_wall_ms"]=elapsed
                            measured[kind]=out.clone();timings[kind].append(sample)
                            operands=sample["dispatch"];assert len(operands)==1
                            expected=transport_bytes(counts,rank,kind=="fp8" and expected_fp8)
                            assert sum(operands[0]["actual_local_input_bytes"])==expected["local_total_bytes"]
                            if kind=="fp8" and expected_fp8:assert sample["quant_local_rows"]==[counts[rank]]
                            else:assert not sample["quant_local_rows"]
                        checks[f"eager_round_{round_}"]=metrics(t,measured["native"],measured["fp8"]);assert_metrics(checks[f"eager_round_{round_}"])
                    first,_=chain("native",False);t.cuda.synchronize();first=first.clone()
                    repeat,_=chain("native",False);t.cuda.synchronize()
                    checks["native_atomic_repeat"]=metrics(t,first,repeat)
                    graph_result={"status":"not_requested"}
                    if args.mode in ("graph","both"):
                        graphs={};captured={}
                        for kind in ("native","fp8"):
                            graph=t.cuda.CUDAGraph()
                            with t.cuda.graph(graph,stream=rt.current_stream()):captured[kind],_=chain(kind,False)
                            graphs[kind]=graph
                        graph_wall={"native":[],"fp8":[]};graph_checks=[]
                        for replay in range(args.graph_replays):
                            fresh=make_inputs(t,device,counts,rank,9500+100*case_index+replay*13)
                            for old,new in zip(inputs,fresh):old.copy_(new)
                            # Routing changes in-place without recapture.
                            for kind in ("native","fp8"):
                                start=time.perf_counter();graphs[kind].replay();t.cuda.synchronize();graph_wall[kind].append((time.perf_counter()-start)*1000)
                            check=metrics(t,captured["native"],captured["fp8"]);assert_metrics(check);graph_checks.append(check)
                        graph_result={"status":"passed","changed_route_checks":graph_checks,"full_chain_wall_ms":{k:summarize(v) for k,v in graph_wall.items()}}
                    stage_names=("quant_local_ms","ag_ms","moe_ms","rs_ms","full_chain_wall_ms")
                    row={"counts":counts,"global_rows":total,"rank":rank,"fp8_selected":expected_fp8,"implementation":buffers["fp8"].plan.launch_plan.implementation,"actual_transport_bytes":{kind:transport_bytes(counts,rank,kind=="fp8" and expected_fp8) for kind in ("native","fp8")},"first_actual_dispatch_operands":{k:v[0]["dispatch"] for k,v in timings.items()},"timing_ms":{kind:{stage:summarize([sample.get(stage,0.0) for sample in samples]) for stage in stage_names} for kind,samples in timings.items()},"checks":checks,"graph":graph_result}
                    ev.emit("case_pass",**row);records.append(row)
                rt.dist.barrier(group=rt.get_dp_group().cpu_group)
            rank_records=[None]*4;rt.dist.all_gather_object(rank_records,records,group=rt.get_dp_group().cpu_group)
            if rank==0:
                report={"status":"four_rank_fp8_chain_passed","physical_gpus":[4,5,6,7],"scope":"synthetic actual prepare/AgRs/PrequantExperts/BF16 RS; not full model or workload score","script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"sources":entry.verify_sources(),"records_by_rank":rank_records}
                (args.output_dir/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
            ev.emit("complete",status="pass")
    except BaseException:
        ev.emit("failure",traceback=traceback.format_exc());raise
    finally:
        if rt is not None:rt.destroy_model_parallel();rt.destroy_distributed_environment()
        ev.handle.close()

if __name__=="__main__":main()
