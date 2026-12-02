"""Four-rank fused quant packet -> real B12X -> qualified BF16 async RS.

New candidate gate only. Imports no GPU code without --run-gpu. No service
management. CPU checks do not imply GPU numerical or lifecycle qualification.
"""
from __future__ import annotations
import argparse,ast,gc,hashlib,importlib.util,json,os,sys,traceback
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace as NS
HERE=Path(__file__).resolve().parent
PATCHES=HERE.parents[1]
FP8=PATCHES/"agrs_fp8_research"
sys.path.insert(0,str(PATCHES))
from packed_fp8_transport_research.fused.chain_contracts import sizes_matrix,bit_exact,numerical,validate_complete,TOLERANCE

def load_base():
    sys.path.insert(0,str(FP8))
    path=FP8/"probe_distributed_fp8.py"
    spec=importlib.util.spec_from_file_location("task3_fused_packet_base",path)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod

class Immediate:
    """Capture-only synchronous result: never owns an eager completion event."""
    def __init__(self,result,inputs):
        self.result=result;self.keepalive=inputs;self.joined=False
    def receive(self):
        self.joined=True
        return self.result

def source_manifest():
    paths=[*HERE.glob("*.py"),FP8/"source_quant.py",FP8/"entry.py",
           FP8/"probe_distributed_fp8.py",PATCHES/"agrs_async_nightly/agrs_async_nightly.py"]
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

class Chain:
    def __init__(self,rt,helper,overlay,entry,source_quant,producer,consumer,layout_cls,
                 experts,pf,prepared,mapping,reducer,activation,counts,id_dtype):
        self.rt,self.helper,self.overlay=rt,helper,overlay
        self.entry,self.source_quant=entry,source_quant
        self.producer,self.consumer,self.layout_cls=producer,consumer,layout_cls
        self.experts,self.pf,self.prepared,self.mapping=experts,pf,prepared,mapping
        self.reducer,self.activation,self.counts=reducer,activation,tuple(counts)
        self.t=rt.torch;self.rank=rt.rank
        self.layout=layout_cls.make(4096,6,self.t.empty((),dtype=id_dtype).element_size())
        self.id_dtype=id_dtype
        self.plan=experts._plan(tokens=sum(counts),topk=6,activation=activation,apply_router_weight_on_input=False)
        if self.plan.launch_plan.implementation!="dynamic":
            raise ValueError("This gate requires dynamic FP8 consumer rows; no silent micro fallback")
        shapes=experts.workspace_shapes(sum(counts),4096,4096,6,256,64,None,activation)
        device=mapping.device
        self.buffers={}
        for kind in ("contiguous","fused"):
            self.buffers[kind]=[
                NS(workspace13=self.t.empty(shapes[0],dtype=self.t.bfloat16,device=device),
                   workspace2=self.t.empty(shapes[1],dtype=self.t.bfloat16,device=device),
                   output=self.t.empty((counts[self.rank],4096),dtype=self.t.bfloat16,device=device))
                for _ in range(2)]
        self.empty=self.t.empty(0,dtype=self.t.uint8,device=device)
        self.async_enqueues=0
        self._workspace_lane=None

    def context(self,lane):
        from contextlib import ExitStack
        from vllm.v1.worker.workspace import use_workspace_lane
        stack=ExitStack()
        stack.enter_context(use_workspace_lane(lane))
        stack.enter_context(self.helper.sizes_context(self.rt,self.counts))
        return stack

    def prepare(self,kind,inputs):
        a,weights,ids=inputs
        group=self.rt.get_ep_group()
        if kind=="contiguous":
            q,scales=self.source_quant.quantize(a)
            operation=lambda:group.dispatch(q,weights,ids,is_sequence_parallel=False,extra_tensors=[scales])
            keepalive=(a,q,scales,weights,ids)
        else:
            packet=self.producer.quantize_packet(a,weights,ids)
            manager=group.device_communicator.all2all_manager
            comm_group=manager._get_comm_group(False)
            sizes=manager._get_sizes(a.shape[0],comm_group)
            if list(sizes)!=list(self.counts):
                raise AssertionError("Packet AG lost per-lane DP sizes")
            operation=lambda:comm_group.all_gatherv(packet,dim=0,sizes=sizes)
            keepalive=(a,weights,ids,packet)
        if self.t.cuda.is_current_stream_capturing():
            return Immediate(operation(),keepalive)
        self.async_enqueues+=1
        return self.overlay._enqueue(operation,keepalive,a.device)

    def fields(self,kind,result):
        if kind=="fused":
            return self.layout.views(result)
        q,w,ids,extras=result
        if len(extras)!=1:raise AssertionError("one native scale field expected")
        return q,extras[0],w,ids

    def expert(self,kind,lane,result):
        q,scales,weights,ids=self.fields(kind,result)
        b=self.buffers[kind][lane]
        partial=self.pf.allocate_fused_expert_output((sum(self.counts),4096),self.t.bfloat16,self.mapping.device,self.reducer)
        if partial is None:
            raise AssertionError("Qualified async combine storage must own the partial")
        if kind=="contiguous":
            # Actual original PrequantExperts.apply, including its native binding.
            self.experts.apply(partial,q,self.empty,self.empty,weights,ids,self.activation,
                256,self.mapping,scales,None,b.workspace13,b.workspace2,None,False)
        else:
            from b12x_ep_adapter_v2 import _vllm_b12x
            scratch=_vllm_b12x._workspace_as_b12x_scratch(b.workspace2,self.plan)
            self.consumer.run_packet(plan=self.plan,scratch=scratch,packet=result,hidden=4096,
                topk=6,id_bytes=self.layout.id_bytes,prepared=self.prepared,output=partial,expert_map=self.mapping)
        return partial

    def run(self,kind,inputs):
        pending={};results={};partials={};snapshots={};finishes={}
        for lane in (0,1):
            with self.context(lane):pending[lane]=self.prepare(kind,inputs[lane])
        # Both payloads remain live before either receiver consumes completion.
        if any(receipt.joined for receipt in pending.values()):
            raise AssertionError("Receipt consumed before reverse receive test")
        for lane in (1,0):
            with self.context(lane):
                results[lane]=pending[lane].receive()
                partials[lane]=self.expert(kind,lane,results[lane])
                snapshots[lane]=partials[lane].clone()
        if not all(receipt.joined for receipt in pending.values()):
            raise AssertionError("Missing AG completion dependency")
        for lane in (0,1):
            q,scales,weights,ids=self.fields(kind,results[lane])
            with self.context(lane):
                finishes[lane]=self.pf.finalize_async(self.buffers[kind][lane].output,partials[lane],
                                                    weights,ids,False,self.reducer)
        for lane in (1,0):
            with self.context(lane):
                hook,receiver=finishes[lane]
                if hook is not None:hook()
                receiver()
        gathered=[self.fields(kind,results[i]) for i in (0,1)]
        packet_ptrs=([results[i].data_ptr() for i in (0,1)] if kind=="fused" else None)
        if len({partials[i].data_ptr() for i in (0,1)})!=2:
            raise AssertionError("Pending workspace lanes alias combine storage")
        if kind=="fused" and len(set(packet_ptrs))!=2:
            raise AssertionError("Pending packets share storage")
        return {"fields":gathered,"partial":[snapshots[i] for i in (0,1)],
                "output":[self.buffers[kind][i].output.clone() for i in (0,1)],
                "partial_ptrs":[partials[i].data_ptr() for i in (0,1)],"packet_ptrs":packet_ptrs}

def make_inputs(base,t,device,counts,rank,seed,route,id_dtype):
    lanes=[]
    for lane in (0,1):
        a,w,ids=base.make_inputs(t,device,counts,rank,seed+lane*13)
        ids=ids.to(id_dtype)
        n=counts[rank]
        if route=="rank0_only":
            # All global expert IDs belong to rank 0; other ranks' partials must be zero.
            ids.copy_(((t.arange(n*6,device=device).reshape(n,6)+seed+lane*7)%64*4).to(id_dtype))
        elif route=="rotating":
            ids.copy_(((t.arange(n,device=device)[:,None]*11+t.arange(6,device=device)[None,:]*37+seed+lane*53)%256).to(id_dtype))
        elif route!="random":raise ValueError(route)
        if n:a[0,:32]=0
        lanes.append((a,w,ids))
    return lanes

def check_pair(t,left,right,rank,route):
    report=[]
    for lane in (0,1):
        for a,b in zip(left["fields"][lane],right["fields"][lane]):bit_exact(t,a,b)
        partial=numerical(t,left["partial"][lane],right["partial"][lane])
        output=numerical(t,left["output"][lane],right["output"][lane])
        if route=="rank0_only" and rank!=0:
            if bool(t.count_nonzero(right["partial"][lane])):
                raise AssertionError("A rank with no selected local expert emitted nonzero partial")
        report.append({"fields_bit_exact":True,"partial":partial,"rs_output":output})
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu",action="store_true")
    parser.add_argument("--cpu-check",action="store_true")
    parser.add_argument("--sizes",default="32,32,32,32;128,128,128,128;3,17,65,0;0,3,17,65")
    parser.add_argument("--rounds",type=int,default=2)
    parser.add_argument("--warmup",type=int,default=1)
    parser.add_argument("--graph-replays",type=int,default=2)
    parser.add_argument("--timeout-seconds",type=int,default=180)
    parser.add_argument("--output-dir",type=Path)
    args=parser.parse_args();matrix=sizes_matrix(args.sizes)
    if args.cpu_check or not args.run_gpu:
        for p in HERE.glob("*.py"):ast.parse(p.read_text())
        assert "torch" not in sys.modules
        print(json.dumps({"status":"chain_gate_CPU_shape_check","GPU_executed":False,"cases":matrix,"limits":TOLERANCE}))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="4,5,6,7" or int(os.environ.get("WORLD_SIZE","0"))!=4 or int(os.environ.get("LOCAL_WORLD_SIZE","0"))!=4:
        raise RuntimeError("Requires coordinator-owned GPUs4–7 and four local torchrun ranks")
    if os.environ.get("TRITON_INTERPRET")=="1":raise RuntimeError("GPU execution requires real compiled kernels")
    if args.output_dir is None or not args.output_dir.resolve().is_relative_to(HERE):
        raise ValueError("New output directory must be inside fused candidate")
    if min(args.rounds,args.warmup,args.graph_replays)<1:raise ValueError("positive rounds required")
    rank,local_rank=int(os.environ["RANK"]),int(os.environ["LOCAL_RANK"])
    base=load_base();ev=base.Evidence(args.output_dir,rank);helper=base.import_helpers();rt=None
    try:
        sys.path[:0]=[str(FP8),str(PATCHES/"b12x_research"),str(PATCHES/"b12x_research/fusion_research"),
                      str(PATCHES/"b12x_research/planner_research")]
        rt=helper.import_runtime(args,rank,local_rank);t=rt.torch;device=t.device("cuda",local_rank)
        with rt.set_current_vllm_config(rt.config):
            rt.init_distributed_environment(world_size=4,rank=rank,local_rank=local_rank,timeout=timedelta(seconds=args.timeout_seconds))
            rt.initialize_model_parallel(backend="nccl");rt.current_stream()
            from vllm.v1.worker.workspace import init_workspace_manager
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation
            from b12x.moe import fused_moe
            init_workspace_manager(device,num_ubatches=1,num_lanes=2)
            overlay=helper.load_overlay();overlay.install()
            import b12x_ep_adapter_v2 as adapter
            import ownership_planner,fusion_entry,task3_b12x_global_model_integration,entry,source_quant
            from packed_fp8_transport_research.fused import source_quant_packet as producer,consumer_entry as consumer
            from packed_fp8_transport_research.fused.packet_layout import PacketLayout
            os.environ.update(TASK3_ENABLE_B12X_EP_RESEARCH="1",TASK3_B12X_EP_FUSED_MAP="1",TASK3_AGRS_FP8_RESEARCH="1")
            adapter.install()
            ownership_planner.install_on_expert_class(adapter.Task3B12xEPExpertsV2,global_experts=256,strategy="ownership")
            task3_b12x_global_model_integration.install();entry.install()
            prepared=base.make_weights(t,fused_moe,device,rank)
            mapping=t.full((256,),-1,dtype=t.int32,device=device)
            mapping[t.arange(rank,256,4,device=device)]=t.arange(64,dtype=t.int32,device=device)
            experts=adapter.make_numerical_test_experts(prepared,mapping,topk=6);experts.__class__=entry.experts_class()
            pf=rt.MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=4)
            reducer=rt.TopKWeightAndReduceNoOP();activation=MoEActivation.SILU
            manifest=source_manifest()
            ev.emit("initialized",geometry={"global_E":256,"local_E":64,"H":4096,"I":2048,"topk":6},
                    baseline="actual contiguous PrequantExperts.apply",
                    candidate="native quant-to-packet -> native AG -> generated strided B12X -> qualified BF16 async RS",
                    source_manifest=manifest,limits=TOLERANCE,no_service_management=True)
            records=[]
            for case_index,counts in enumerate(matrix):
                for id_dtype in (t.int32,t.int64):
                    chain=Chain(rt,helper,overlay,entry,source_quant,producer,consumer,PacketLayout,experts,pf,
                                prepared,mapping,reducer,activation,counts,id_dtype)
                    inputs=make_inputs(base,t,device,counts,rank,1000+case_index*100,"random",id_dtype)
                    source_quant.warmup();producer.warmup(4096,6,chain.layout.id_bytes)
                    eager_checks=[];eager_ptrs={}
                    def coordinated(stage,fn):return helper.coordinated_check(rt,ev,stage,fn)
                    with t.inference_mode():
                        # Prime both complete chains before any capture.
                        for repeat in range(args.warmup+args.rounds):
                            route=("random","rotating","rank0_only")[repeat%3]
                            fresh=make_inputs(base,t,device,counts,rank,2000+case_index*100+repeat*31,route,id_dtype)
                            for dest,src in zip(inputs,fresh):
                                for a,b in zip(dest,src):a.copy_(b)
                            outputs={}
                            for kind in (("contiguous","fused") if repeat%2==0 else ("fused","contiguous")):
                                outputs[kind]=chain.run(kind,inputs);t.cuda.synchronize()
                                eager_ptrs[kind]=outputs[kind]["partial_ptrs"]
                            checked=coordinated(f"eager/{case_index}/{id_dtype}/{repeat}",
                                lambda:check_pair(t,outputs["contiguous"],outputs["fused"],rank,route))
                            eager_checks.append({"route":route,"checks":checked})
                        graphs={};captured={};graph_ptrs={}
                        for kind in ("contiguous","fused"):
                            before=chain.async_enqueues
                            graph=t.cuda.CUDAGraph()
                            with t.cuda.graph(graph,stream=rt.current_stream()):
                                captured[kind]=chain.run(kind,inputs)
                            if chain.async_enqueues!=before:raise AssertionError("Eager receipt entered capture")
                            graphs[kind]=graph;graph_ptrs[kind]=captured[kind]["partial_ptrs"]
                            if set(graph_ptrs[kind])&set(eager_ptrs[kind]):
                                raise AssertionError("Capture reused eager completion-owned combine storage")
                        graph_checks=[]
                        for replay in range(args.graph_replays):
                            route=("rotating","rank0_only")[replay%2]
                            fresh=make_inputs(base,t,device,counts,rank,5000+case_index*100+replay*53,route,id_dtype)
                            for dest,src in zip(inputs,fresh):
                                for a,b in zip(dest,src):a.copy_(b)
                            for kind in ("contiguous","fused"):graphs[kind].replay()
                            t.cuda.synchronize()
                            graph_checks.append(coordinated(f"graph/{case_index}/{id_dtype}/{replay}",
                                lambda:check_pair(t,captured["contiguous"],captured["fused"],rank,route)))
                            # Eager writes use separate domains; compare against
                            # independent execution and then replay again.
                            current={}
                            for kind in ("contiguous","fused"):
                                current[kind]=chain.run(kind,inputs);t.cuda.synchronize()
                                coordinated(f"graph-eager/{case_index}/{id_dtype}/{replay}/{kind}",
                                    lambda kind=kind:check_pair(t,current[kind],captured[kind],rank,route))
                            for kind in ("contiguous","fused"):graphs[kind].replay()
                            t.cuda.synchronize()
                            coordinated(f"graph-eager-graph/{case_index}/{id_dtype}/{replay}",
                                lambda:check_pair(t,captured["contiguous"],captured["fused"],rank,route))
                    record={"rank":rank,"passed":True,"counts":counts,"id_dtype":str(id_dtype),
                            "eager":eager_checks,"graphs":graph_checks,"reverse_receivers":[1,0],
                            "eager_partial_ptrs":eager_ptrs,"graph_partial_ptrs":graph_ptrs,
                            "native_DBO_threads_tested":False,"fullmodel_score":None}
                    ev.emit("case_pass",**record);records.append(record)
                    del captured,graphs,chain;gc.collect()
                    rt.dist.barrier(group=rt.get_dp_group().cpu_group)
            gathered=[None]*4;rt.dist.all_gather_object(gathered,records,group=rt.get_dp_group().cpu_group)
            validate_complete(gathered,len(matrix)*2)
            if rank==0:
                report={"status":"four_rank_fused_packet_B12X_RS_passed","source_manifest":manifest,
                        "records_by_rank":gathered,"tolerances":TOLERANCE,
                        "physical_gpus":[4,5,6,7],"GPU_operator_qualified":True,
                        "native_DBO_threads_qualified":False,"full_model_qualified":False}
                with (args.output_dir/"summary.json").open("x") as handle:json.dump(report,handle,indent=2)
            ev.emit("complete",status="pass")
    except BaseException:
        ev.emit("failure",traceback=traceback.format_exc());raise
    finally:
        if rt is not None:rt.destroy_model_parallel();rt.destroy_distributed_environment()
        ev.handle.close()
if __name__=="__main__":main()
