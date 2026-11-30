"""New packed-FP8 transport only; does not rerun MoE correctness qualification.

Runs the actual pinned AgRs manager and NCCL, with original async Receipt.
No model weights, service startup or termination. CPU --cpu-check is the default.
"""
from __future__ import annotations
import argparse,ast,hashlib,importlib.util,json,os,statistics,sys,time,traceback
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from packed_fp8_transport_research import packed_transport as candidate

def load_helper():
    path=HERE.parent/"agrs_async_nightly/cuda_microbench.py"
    spec=importlib.util.spec_from_file_location("task3_packed_runtime_helpers",path)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod

def parse_cases(text):
    result=[tuple(int(x) for x in part.split(",")) for part in text.split(";")]
    if any(len(x)!=4 or min(x)<0 or sum(x)==0 for x in result):
        raise ValueError("Need nonnegative DP4 sizes with some real work")
    return result

def inputs(t,device,rows,rank,lane,hidden,topk,id_type):
    specs=((hidden,t.uint8),(hidden//32,t.uint8),(topk,t.float32),(topk,id_type))
    tensors=[]
    for index,(width,dtype) in enumerate(specs):
        out=t.empty((rows,width),dtype=dtype,device=device)
        raw=out.view(t.uint8)
        raw.copy_((t.arange(raw.numel(),device=device,dtype=t.int64).reshape(raw.shape)
                   +rank*37+lane*71+index*19).to(t.uint8))
        tensors.append(out)
    return tuple(tensors)

def flatten(result):
    q,w,ids,extras=result
    return q,extras[0],w,ids

def exact(t,actual,expected):
    for a,b in zip(flatten(actual),flatten(expected)):
        assert a.dtype==b.dtype and a.shape==b.shape and a.is_contiguous()
        assert t.equal(a.view(t.uint8),b.view(t.uint8))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-gpu",action="store_true")
    p.add_argument("--cpu-check",action="store_true")
    p.add_argument("--sizes",default="32,32,32,32;128,128,128,128;3,17,65,0;0,3,17,65")
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--rounds",type=int,default=10)
    p.add_argument("--hidden",type=int,default=4096)
    p.add_argument("--topk",type=int,default=6)
    p.add_argument("--timeout-seconds",type=int,default=120)
    p.add_argument("--output-dir",type=Path)
    args=p.parse_args()
    cases=parse_cases(args.sizes)
    if args.cpu_check or not args.run_gpu:
        for file in HERE.glob("*.py"):ast.parse(file.read_text())
        assert "torch" not in sys.modules
        print(json.dumps({"cpu_check":True,"cuda_initialized":False,"cases":cases,
                          "actual_manager_and_async_receipt":True,"gpu_executed":False}))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="4,5,6,7":
        raise RuntimeError("Only the coordinator-allocated GPU 4,5,6,7 window is supported")
    if int(os.environ.get("WORLD_SIZE","0"))!=4 or int(os.environ.get("LOCAL_WORLD_SIZE","0"))!=4:
        raise RuntimeError("Use the task3 pinned Python and single-node torchrun with four processes")
    if os.environ.get("TRITON_INTERPRET")=="1":raise RuntimeError("GPU canary must use compiled Triton")
    if args.output_dir is None or not args.output_dir.resolve().is_relative_to(HERE):
        raise ValueError("Use a new output directory under this candidate")
    if args.rounds<1 or args.warmup<1:raise ValueError("Positive rounds required")
    rank,local_rank=int(os.environ["RANK"]),int(os.environ["LOCAL_RANK"])
    args.output_dir.mkdir(parents=True,exist_ok=True)
    log=(args.output_dir/f"rank{rank}.jsonl").open("x",buffering=1)
    def emit(event,**data):
        row={"rank":rank,"event":event,**data};log.write(json.dumps(row,default=str)+"\n")
        if rank==0:print(json.dumps(row,default=str),flush=True)
    helper=load_helper();rt=None
    try:
        rt=helper.import_runtime(args,rank,local_rank)
        t=rt.torch;device=t.device("cuda",local_rank)
        from packed_fp8_transport_research.triton_codec import TritonCodec
        with rt.set_current_vllm_config(rt.config):
            rt.init_distributed_environment(world_size=4,rank=rank,local_rank=local_rank,
                                            timeout=timedelta(seconds=args.timeout_seconds))
            rt.initialize_model_parallel(backend="nccl");rt.current_stream()
            overlay=helper.load_overlay();overlay.install()
            from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
            group=rt.get_ep_group()
            manager=group.device_communicator.all2all_manager
            assert isinstance(manager,AgRsAll2AllManager)
            original=AgRsAll2AllManager.dispatch
            class CountedCodec(TritonCodec):
                calls=0
                def pack(self,*args):
                    self.calls+=1
                    return super().pack(*args)
            codec=CountedCodec()
            packed=candidate.make_dispatch(original,t,codec)
            emit("initialized",source_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                                             for name in ("packed_transport.py","triton_codec.py","gpu_canary.py")},
                 scope="transport only, actual native AgRs/NCCL/async event receipt; not full model")

            def dispatch(kind,fields,counts):
                q,s,w,i=fields
                fn=original if kind=="native" else packed
                with helper.sizes_context(rt,counts):
                    return fn(manager,q,w,i,extra_tensors=[s])

            def async_two(kind,lanes,counts):
                receipts=[]
                for fs in lanes:
                    with helper.sizes_context(rt,counts):
                        receipts.append(overlay._enqueue(lambda fs=fs:dispatch(kind,fs,counts),fs,device))
                out={}
                for lane in (1,0):out[lane]=receipts[lane].receive()
                return [out[0],out[1]]

            def agree_check(fn):
                error=None
                try:fn()
                except BaseException:error=traceback.format_exc()
                errors=[None]*4
                rt.dist.all_gather_object(errors,error,group=rt.get_dp_group().cpu_group)
                if any(errors):
                    emit("failed",errors=errors)
                    raise AssertionError("Bitwise transport mismatch")

            all_records=[]
            for counts in cases:
                for id_type in (t.int32,t.int64):
                    lanes=[inputs(t,device,counts[rank],rank,lane,args.hidden,args.topk,id_type) for lane in (0,1)]
                    # Independent rank-order oracle, avoiding any common native error.
                    expected=[]
                    for lane in (0,1):
                        peers=[inputs(t,device,counts[r],r,lane,args.hidden,args.topk,id_type) for r in range(4)]
                        q,s,w,i=[t.cat([peer[field] for peer in peers]) for field in range(4)]
                        expected.append((q,w,i,[s]))
                    samples={"native":[],"packed":[]};wall={"native":[],"packed":[]}
                    for repeat in range(args.warmup+args.rounds):
                        results={}
                        for kind in (("native","packed") if repeat%2==0 else ("packed","native")):
                            t.cuda.synchronize()
                            start,end=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
                            before=time.perf_counter();start.record()
                            results[kind]=async_two(kind,lanes,counts)
                            end.record();end.synchronize()
                            if repeat>=args.warmup:
                                samples[kind].append(start.elapsed_time(end))
                                wall[kind].append((time.perf_counter()-before)*1000)
                        agree_check(lambda:[exact(t,results[kind][lane],expected[lane])
                                            for kind in ("native","packed") for lane in (0,1)])
                        if sum(counts):
                            assert results["packed"][0][0].data_ptr()!=results["packed"][1][0].data_ptr()
                    # Capture enters the declared native fallback, not the
                    # eager packet codec or external Receipt event path.
                    q,s,w,i=lanes[0]
                    before_capture=codec.calls
                    graph=t.cuda.CUDAGraph()
                    with helper.sizes_context(rt,counts), t.cuda.graph(graph,stream=rt.current_stream()):
                        captured=packed(manager,q,w,i,extra_tensors=[s])
                    assert codec.calls==before_capture
                    t.cuda.synchronize()
                    for field in lanes[0]:field.view(t.uint8).add_(7)
                    graph.replay();t.cuda.synchronize()
                    reference=dispatch("native",lanes[0],counts)
                    t.cuda.synchronize()
                    agree_check(lambda:exact(t,captured,reference))
                    gathered=[None]*4
                    rt.dist.all_gather_object(gathered,{"gpu_ms":samples,"wall_ms":wall},group=rt.get_dp_group().cpu_group)
                    maxima={kind:[max(r["gpu_ms"][kind][i] for r in gathered) for i in range(args.rounds)]
                            for kind in ("native","packed")}
                    record={"sizes":counts,"id_dtype":str(id_type),"bit_exact":True,
                            "two_pending_reverse_receivers":True,"graph_native_fallback_changed_bytes":True,
                            "gpu_max_across_rank_p50_ms":{k:statistics.median(v) for k,v in maxima.items()},
                            "all_rank_samples":gathered,
                            "timing_scope":"two sequential AGs with two receipts; includes pack/unpack; no MoE/RS",
                            "fullmodel_score":None}
                    emit("passed",**record);all_records.append(record)
            emit("complete",cases=len(all_records),gpu_transport_qualified=True,fullmodel_qualified=False)
    except BaseException:
        emit("exception",traceback=traceback.format_exc())
        raise
    finally:
        if rt is not None:
            rt.destroy_model_parallel()
            rt.destroy_distributed_environment()
        log.close()

if __name__=="__main__":main()
