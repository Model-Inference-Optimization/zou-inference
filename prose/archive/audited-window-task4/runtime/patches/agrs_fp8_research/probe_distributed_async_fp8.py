"""Real four-rank async FP8 AgRs/PrequantExperts/BF16 RS qualification.

CPU checks do not import torch. GPU execution needs an explicitly coordinated
idle GPU4-7 window; this harness never starts or stops a model service.
"""
from __future__ import annotations
import argparse, ast, hashlib, json, os, sys, threading, time, traceback
from datetime import timedelta
from pathlib import Path
from types import MethodType, SimpleNamespace
import probe_distributed_fp8 as base

ROOT=Path(__file__).resolve().parent

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu-check",action="store_true")
    p.add_argument("--run-gpu",action="store_true")
    p.add_argument("--sizes",default=base.DEFAULT_SIZES)
    p.add_argument("--mode",choices=("eager","graph","both"),default="both")
    p.add_argument("--rounds",type=int,default=2)
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--graph-replays",type=int,default=2)
    p.add_argument("--dbo-layers",type=int,default=3)
    p.add_argument("--timeout-seconds",type=int,default=240)
    p.add_argument("--output-dir",type=Path)
    return p

def cpu_check(args):
    for path in ROOT.glob("*.py"):ast.parse(path.read_text())
    sizes=base.parse_sizes(args.sizes)
    attrs={n.attr for n in ast.walk(ast.parse(Path(__file__).read_text())) if isinstance(n,ast.Attribute)}
    assert {"prepare_async","finalize_async","apply","_prepare","_finalize","make_ubatch_contexts"} <= attrs
    assert not {"all_gather_into_tensor","reduce_scatter_tensor"} & attrs
    assert "torch" not in sys.modules
    result={"status":"async_distributed_harness_cpu_contract_passed","cuda_initialized":False,
            "cases":sizes,"lanes":2,"receive_order":[1,0],"actual_modular_DBO":True,
            "DBO_layers":[args.dbo_layers,args.dbo_layers+1],
            "graph":"real prepare_async/finalize_async capture branches, changed routes, eager reuse",
            "gpu_qualification":"pending"}
    print(json.dumps(result));return result

class Operations:
    """Observe actual transport on its executing stream; no synthetic transport."""
    def __init__(self,t):
        self.t=t;self.phase="setup";self.lock=threading.Lock();self.items=[]
    def add(self,op,**data):
        with self.lock:self.items.append({"phase":self.phase,"operation":op,"thread":threading.get_ident(),**data})
    def quantizer(self,original):
        def quantize(a):
            self.add("quantize",local_rows=int(a.shape[0]))
            return original(a)
        return quantize
    def dispatch(self,original):
        def dispatch(a,w,i,*args,**kwargs):
            tensors=[a,w,i,*(kwargs.get("extra_tensors") or [])]
            self.add("AG",capturing=self.t.cuda.is_current_stream_capturing(),
                     dtypes=[str(v.dtype) for v in tensors],
                     shapes=[list(v.shape) for v in tensors],
                     bytes=[v.numel()*v.element_size() for v in tensors])
            return original(a,w,i,*args,**kwargs)
        return dispatch
    def combine(self,original):
        def combine(a,out,*args,**kwargs):
            self.add("RS",capturing=self.t.cuda.is_current_stream_capturing(),
                     input_dtype=str(a.dtype),output_dtype=str(out.dtype),
                     input_shape=list(a.shape),output_shape=list(out.shape))
            return original(a,out,*args,**kwargs)
        return combine
    def start(self,phase):
        self.phase=phase;self.items=[]
    def verify(self,counts,rank,fp8,operations):
        ag=[v for v in self.items if v["operation"]=="AG"]
        rs=[v for v in self.items if v["operation"]=="RS"]
        quant=[v for v in self.items if v["operation"]=="quantize"]
        assert len(ag)==len(rs)==operations,(len(ag),len(rs),operations)
        expected=base.transport_bytes(counts,rank,fp8)
        for item in ag:
            assert sum(item["bytes"])==expected["local_total_bytes"],item
            assert item["dtypes"][0]==("torch.uint8" if fp8 else "torch.bfloat16"),item
        for item in rs:
            assert item["input_dtype"]==item["output_dtype"]=="torch.bfloat16",item
        assert [v["local_rows"] for v in quant]==([counts[rank]]*operations if fp8 else []),quant
        return list(self.items)

def receive(callbacks):
    hook,receiver=callbacks if isinstance(callbacks,tuple) else (None,callbacks)
    if hook is not None:hook()
    return receiver()

def main():
    args=parser().parse_args()
    if args.cpu_check:cpu_check(args);return
    matrix=base.parse_sizes(args.sizes)
    if not args.run_gpu or os.environ.get("CUDA_VISIBLE_DEVICES")!="4,5,6,7":
        raise SystemExit("Explicit --run-gpu and CUDA_VISIBLE_DEVICES=4,5,6,7 required")
    if int(os.environ.get("WORLD_SIZE","0"))!=4 or int(os.environ.get("LOCAL_WORLD_SIZE","0"))!=4:
        raise SystemExit("Use single-node torchrun --nproc-per-node=4")
    if min(args.rounds,args.warmup,args.graph_replays,args.dbo_layers)<1:raise ValueError("positive iterations required")
    if args.output_dir is None or not args.output_dir.resolve().is_relative_to(ROOT):
        raise ValueError("NEW output directory inside isolated FP8 patch required")
    rank,local_rank=int(os.environ["RANK"]),int(os.environ["LOCAL_RANK"])
    ev=base.Evidence(args.output_dir,rank);rt=None
    try:
        sys.path[:0]=[str(ROOT),str(ROOT.parent/"b12x_research"),str(ROOT.parent/"b12x_research/fusion_research"),str(ROOT.parent/"b12x_research/planner_research")]
        helper=base.import_helpers();rt=helper.import_runtime(args,rank,local_rank)
        t=rt.torch;device=t.device("cuda",local_rank)
        with rt.set_current_vllm_config(rt.config):
            rt.init_distributed_environment(world_size=4,rank=rank,local_rank=local_rank,timeout=timedelta(seconds=args.timeout_seconds))
            rt.initialize_model_parallel(backend="nccl");rt.current_stream()
            from vllm.v1.worker.workspace import init_workspace_manager,use_workspace_lane
            from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernelModularImpl
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation
            from b12x.moe import fused_moe
            init_workspace_manager(device,num_ubatches=2,num_lanes=2)
            overlay=helper.load_overlay();overlay.install()
            import b12x_ep_adapter_v2 as adapter
            import ownership_planner,fusion_entry,task3_b12x_global_model_integration,entry,source_quant,fp8_async_bridge
            os.environ.update(TASK3_ENABLE_B12X_EP_RESEARCH="1",TASK3_B12X_EP_FUSED_MAP="1",TASK3_AGRS_FP8_RESEARCH="1",TASK3_AGRS_FP8_ASYNC_BRIDGE="1")
            adapter.install()
            ownership_planner.install_on_expert_class(adapter.Task3B12xEPExpertsV2,global_experts=256,strategy="ownership")
            task3_b12x_global_model_integration.install()
            ops=Operations(t);source_quant.quantize=ops.quantizer(source_quant.quantize)
            entry.install();bridge_metadata=fp8_async_bridge.install(overlay)
            cls=rt.MoEPrepareAndFinalizeNaiveDPEPModular
            assert cls.finalize_async is overlay._finalize_async
            group=rt.get_ep_group()
            group.dispatch=ops.dispatch(group.dispatch)
            group.combine_into_output=ops.combine(group.combine_into_output)
            prepared=base.make_weights(t,fused_moe,device,rank)
            mapping=t.full((256,),-1,dtype=t.int32,device=device)
            mapping[t.arange(rank,256,4,device=device)]=t.arange(64,dtype=t.int32,device=device)
            activation=MoEActivation.SILU;reducer=rt.TopKWeightAndReduceNoOP()
            empty=t.empty(0,dtype=t.uint8,device=device)
            # Both paths use the incumbent mapped expert frontend; comparison
            # does not accidentally credit removal of EPv2 route remapping.
            experts={}
            pfs={}
            for kind in ("native","fp8"):
                experts[kind]=adapter.make_numerical_test_experts(prepared,mapping,topk=6)
                experts[kind].__class__=(entry.experts_class() if kind=="fp8" else task3_b12x_global_model_integration.Task3B12xEPFusedGlobalModelExperts)
                pfs[kind]=cls(num_dispatchers=4)
                if kind=="native":pfs[kind].prepare_async=MethodType(overlay._prepare_async,pfs[kind])
            ev.emit("initialized",bridge=bridge_metadata,geometry={"E":256,"local_E":64,"H":4096,"I":2048,"topk":6},
                    actual_async_prepare_finalize=True,baseline="BF16 async + same incumbent fused-map experts",fullmodel_score=None)
            records=[]
            for case_index,counts in enumerate(matrix):
                total=sum(counts);buffers={}
                inputs=[base.make_inputs(t,device,counts,rank,18000+case_index*100+lane*13) for lane in range(2)]
                for kind in ("native","fp8"):
                    ex=experts[kind]
                    plan=ex._plan(tokens=total,topk=6,activation=activation,apply_router_weight_on_input=False)
                    shapes=ex.workspace_shapes(total,4096,4096,6,256,64,None,activation)
                    buffers[kind]=[]
                    for lane in range(2):
                        owner=object.__new__(FusedMoEKernelModularImpl)
                        owner.prepare_finalize=pfs[kind];owner.fused_experts=ex
                        buffers[kind].append(SimpleNamespace(experts=ex,owner=owner,plan=plan,
                            workspace13=t.empty(shapes[0],dtype=t.bfloat16,device=device),
                            workspace2=t.empty(shapes[1],dtype=t.bfloat16,device=device),
                            output=t.empty((counts[rank],4096),dtype=t.bfloat16,device=device)))
                selected=entry.dispatch_uses_fp8(mapping,total)
                assert selected==(buffers["fp8"][0].plan.launch_plan.implementation=="dynamic")
                def expert(kind,lane,result):
                    b=buffers[kind][lane];pf=pfs[kind]
                    a,scales,meta,ids,weights=result
                    assert a.dtype==(t.uint8 if kind=="fp8" and selected else t.bfloat16)
                    assert (scales is not None)==(kind=="fp8" and selected)
                    partial=pf.allocate_fused_expert_output((total,4096),t.bfloat16,device,reducer)
                    if partial is None:partial=t.empty((total,4096),dtype=t.bfloat16,device=device)
                    b.experts.apply(partial,a,empty,empty,weights,ids,activation,256,mapping,scales,None,b.workspace13,b.workspace2,meta,False)
                    return partial
                def multilane(kind):
                    pending={};results={};partials={};finishes={};pf=pfs[kind]
                    for lane in (0,1):
                        with use_workspace_lane(lane),helper.sizes_context(rt,counts):
                            pending[lane]=pf.prepare_async(*inputs[lane],256,mapping,False,experts[kind].quant_config,True)
                    for lane in (1,0):
                        with use_workspace_lane(lane),helper.sizes_context(rt,counts):
                            results[lane]=receive(pending[lane])
                            partials[lane]=expert(kind,lane,results[lane])
                    for lane in (0,1):
                        with use_workspace_lane(lane),helper.sizes_context(rt,counts):
                            result=results[lane]
                            finishes[lane]=pf.finalize_async(buffers[kind][lane].output,partials[lane],result[4],result[3],False,reducer)
                    for lane in (1,0):
                        with use_workspace_lane(lane),helper.sizes_context(rt,counts):receive(finishes[lane])
                    pointers={"activation":[results[i][0].data_ptr() for i in range(2)],
                              "partial":[partials[i].data_ptr() for i in range(2)],
                              "output":[buffers[kind][i].output.data_ptr() for i in range(2)]}
                    if selected and kind=="fp8":pointers["scale"]=[results[i][1].data_ptr() for i in range(2)]
                    for name,ptrs in pointers.items():
                        if name!="output" or counts[rank]:assert len(set(ptrs))==2,(name,ptrs)
                    return [buffers[kind][i].output for i in range(2)],pointers
                def modular(kind,lane):
                    b=buffers[kind][lane];a,w,ids=inputs[lane]
                    result=b.owner._prepare(a,w,ids,256,mapping,False)
                    partial=expert(kind,lane,result)
                    b.owner._finalize(b.output,partial,a,result[4],result[3],False,None,None)
                    return b.output,partial.data_ptr()
                def checks(native,candidate):
                    result=[base.metrics(t,a,b) for a,b in zip(native,candidate)]
                    for item in result:base.assert_metrics(item)
                    return result
                def coordinated(stage,fn):
                    return helper.coordinated_check(rt,ev,stage,fn)
                with t.inference_mode():
                    eager_checks=[];operands=[];eager_ptrs={}
                    for iteration in range(args.warmup+args.rounds):
                        outputs={}
                        for kind in (("native","fp8") if iteration%2==0 else ("fp8","native")):
                            ops.start(f"eager/{kind}")
                            out,ptrs=multilane(kind);t.cuda.synchronize()
                            proof=ops.verify(counts,rank,kind=="fp8" and selected,2)
                            outputs[kind]=[v.clone() for v in out];eager_ptrs[kind]=ptrs
                            if iteration==args.warmup:operands.extend(proof)
                        eager_checks.append(coordinated(f"eager/{case_index}/{iteration}",lambda:checks(outputs["native"],outputs["fp8"])))
                    graph_report={"status":"not_requested"}
                    if args.mode in ("graph","both"):
                        graphs={};captured={};graph_ptrs={}
                        for kind in ("native","fp8"):
                            ops.start(f"capture/{kind}");graph=t.cuda.CUDAGraph()
                            with t.cuda.graph(graph,stream=rt.current_stream()):
                                captured[kind],graph_ptrs[kind]=multilane(kind)
                            ops.verify(counts,rank,kind=="fp8" and selected,2)
                            assert not set(graph_ptrs[kind]["partial"]) & set(eager_ptrs[kind]["partial"])
                            graphs[kind]=graph
                        changed=[]
                        for replay in range(args.graph_replays):
                            for lane in (0,1):
                                fresh=base.make_inputs(t,device,counts,rank,24000+case_index*100+lane*13+replay*37)
                                for target,source in zip(inputs[lane],fresh):target.copy_(source)
                            for kind in ("native","fp8"):graphs[kind].replay();t.cuda.synchronize()
                            changed.append(coordinated(f"graph/{case_index}/{replay}",lambda:checks(captured["native"],captured["fp8"])))
                            outputs={}
                            for kind in ("native","fp8"):
                                out,_=multilane(kind);t.cuda.synchronize();outputs[kind]=[v.clone() for v in out]
                            coordinated(f"graph-eager/{case_index}/{replay}",lambda:checks(outputs["native"],outputs["fp8"]))
                        graph_report={"status":"passed","changed_inputs_and_routes":changed,"eager_graph_partial_storage_distinct":True,"pointers":graph_ptrs}
                    # Two native UBatchContext threads invoke the installed
                    # ModularKernel _prepare/_finalize callbacks and peer yields.
                    dbo_results={};dbo_ptrs={};dbo_proofs={}
                    for kind in ("native","fp8"):
                        compute,comm=rt.current_stream(),t.cuda.Stream()
                        barrier=threading.Barrier(3,timeout=args.timeout_seconds)
                        contexts=[]
                        for lane in (0,1):
                            md=rt.DPMetadata(t.tensor(counts,dtype=t.int32),local_sizes=list(counts))
                            contexts.append(rt.ForwardContext(no_compile_layers={},attn_metadata={},slot_mapping={},dp_metadata=md))
                        ubatches=rt.ubatching.make_ubatch_contexts(2,compute,comm,contexts,barrier)
                        outputs=[None,None];ptrs=[None,None];errors=[None,None]
                        ops.start(f"dbo/{kind}")
                        def worker(index):
                            try:
                                t.cuda.set_device(local_rank)
                                with t.inference_mode(),ubatches[index]:
                                    for _ in range(args.dbo_layers+index):
                                        outputs[index],ptrs[index]=modular(kind,index)
                            except BaseException:
                                errors[index]=traceback.format_exc()
                                for ctx in ubatches:ctx.cpu_wait_event.set()
                        with rt.override_forward_context(None):
                            threads=[threading.Thread(target=worker,args=(lane,),daemon=True) for lane in (0,1)]
                            for thread in threads:thread.start()
                            barrier.wait();ubatches[0].cpu_wait_event.set()
                            for thread in threads:thread.join(timeout=args.timeout_seconds)
                            if any(thread.is_alive() for thread in threads):
                                ev.emit("dbo_timeout",kind=kind,counts=counts,errors=errors);os._exit(124)
                        t.cuda.set_stream(compute);t.cuda.synchronize()
                        def verify_dbo():
                            assert not any(errors),errors
                            assert len(set(ptrs))==2,ptrs
                            return ops.verify(counts,rank,kind=="fp8" and selected,args.dbo_layers*2+1)
                        dbo_proofs[kind]=coordinated(f"dbo-execution/{case_index}/{kind}",verify_dbo)
                        dbo_results[kind]=[v.clone() for v in outputs];dbo_ptrs[kind]=ptrs
                    dbo_check=coordinated(f"dbo-crosspath/{case_index}",lambda:checks(dbo_results["native"],dbo_results["fp8"]))
                    # Compare DBO outputs with independent sequential execution
                    # on exactly the same changed input/route tensors.
                    sequential={}
                    for kind in ("native","fp8"):
                        out,_=multilane(kind);t.cuda.synchronize();sequential[kind]=[v.clone() for v in out]
                        coordinated(f"dbo-sequential/{case_index}/{kind}",lambda:checks(sequential[kind],dbo_results[kind]))
                    row={"rank":rank,"counts":counts,"global_rows":total,"fp8_selected":selected,
                         "eager_checks":eager_checks,"reverse_receive_order":[1,0],"eager_lane_pointers":eager_ptrs,
                         "actual_operands":operands,"graph":graph_report,
                         "dbo":{"status":"passed","actual_ubatch_contexts":True,"actual_modular_callbacks":True,
                                "layers":[args.dbo_layers,args.dbo_layers+1],"absent_peer_tail":True,
                                "checks":dbo_check,"partial_pointers":dbo_ptrs,"actual_operands":dbo_proofs},
                         "actual_transport_bytes":{kind:base.transport_bytes(counts,rank,kind=="fp8" and selected) for kind in ("native","fp8")}}
                    ev.emit("case_pass",**row);records.append(row)
                rt.dist.barrier(group=rt.get_dp_group().cpu_group)
            gathered=[None]*4;rt.dist.all_gather_object(gathered,records,group=rt.get_dp_group().cpu_group)
            if rank==0:
                report={"status":"four_rank_async_fp8_chain_passed","physical_gpus":[4,5,6,7],
                        "scope":"real async AgRs + real PrequantExperts + native async BF16 RS; two workspace lanes, two native DBO ubatches, Graph; no full-model throughput claim",
                        "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"bridge":bridge_metadata,
                        "sources":entry.verify_sources(),"records_by_rank":gathered}
                (args.output_dir/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
            ev.emit("complete",status="pass")
    except BaseException:
        ev.emit("failure",traceback=traceback.format_exc());raise
    finally:
        if rt is not None:rt.destroy_model_parallel();rt.destroy_distributed_environment()
        ev.handle.close()

if __name__=="__main__":main()

