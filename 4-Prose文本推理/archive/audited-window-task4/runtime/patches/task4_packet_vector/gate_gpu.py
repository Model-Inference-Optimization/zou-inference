"""Root-only single-GPU byte protocol/graph/lifetime A/B. No model or service actions."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,statistics,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parent
TASK4=ROOT.parents[2]
sys.path.insert(0,str(ROOT.parent))
from task4_packet_vector.integration import verify_sources

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-gpu",action="store_true")
    p.add_argument("--gpu",type=int,choices=range(4,8),default=4)
    p.add_argument("--output",type=Path)
    p.add_argument("--quick",action="store_true")
    args=p.parse_args();manifest=verify_sources()
    if not args.run_gpu:
        print(json.dumps(dict(status="prepared_GPU_not_executed",rows=manifest["gate_rows"],GPU_launched=False)))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=str(args.gpu):raise RuntimeError("Exactly one matching allocated physical GPU required")
    if os.environ.get("TASK4_RUNTIME")!="0":raise RuntimeError("Use TASK4_RUNTIME=0 for isolated gate")
    busy=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).strip()
    if busy:raise RuntimeError("GPU is occupied; no process will be signaled: "+busy)
    if args.output is None or not args.output.resolve().is_relative_to(TASK4/"results") or args.output.exists():raise RuntimeError("Fresh task4/results directory required")
    args.output.mkdir(parents=True)
    for key,value in dict(B12X_COMPILE_CACHE_DIR=str(args.output/"cache/b12x"),CUTE_DSL_CACHE_DIR=str(args.output/"cache/cute"),CUTE_DSL_DUMP_DIR=str(args.output/"cache/cute-dump"),XDG_CACHE_HOME=str(args.output/"cache/xdg"),TMPDIR=str(args.output/"cache/tmp")).items():
        os.environ[key]=value;Path(value).mkdir(parents=True,exist_ok=True)
    report=dict(status="running",passed=False,sources=manifest["sources"],GPU_launched=True,cases=[],quick=args.quick,
      model_tested=False,collectives_tested=False,native_DBO_threads_tested=False,end_to_end_gain=None)
    def save():(args.output/"gate.json").write_text(json.dumps(report,indent=2)+"\n")
    save()
    try:
        import torch,cutlass,cutlass.cute as cute
        from b12x._lib.utils import make_ptr,current_cuda_stream
        from task4_packet_vector import producer as candidate
        from packed_fp8_transport_research.fused import source_quant_packet as reference
        from packed_fp8_transport_research.fused.packet_layout import PacketLayout,validate_views
        torch.cuda.set_device(0);torch.manual_seed(211121)
        props=torch.cuda.get_device_properties(0)
        if (props.major,props.minor)!=(12,0):raise RuntimeError("SM120 gate required")
        report["device"]=dict(name=props.name,compute_capability=[props.major,props.minor])
        def make_inputs(rows,id_bytes,seed):
            torch.manual_seed(seed)
            a=torch.randn((rows,4096),device="cuda",dtype=torch.bfloat16)
            if rows:
                # Positive/negative zeros, subnormals, extrema and nonfinite codes.
                raw=torch.tensor([0,32768,1,32769,127,32895,128,32639,65407,32640,65408,32704,65472,32641,65535,16256]*2,device="cuda",dtype=torch.int32).to(torch.uint16)
                a[0,:32].view(torch.uint16).copy_(raw)
            weights=torch.empty((rows,6),device="cuda",dtype=torch.float32)
            ids=torch.empty((rows,6),device="cuda",dtype=torch.int32 if id_bytes==4 else torch.int64)
            for item in (weights,ids):
                item.view(torch.uint8).copy_(torch.randint(0,256,item.view(torch.uint8).shape,device="cuda",dtype=torch.uint8))
            return a,weights,ids
        def equal(a,b):return a.shape==b.shape and a.dtype==b.dtype and bool(torch.equal(a.view(torch.uint8),b.view(torch.uint8)))
        def check_pair(inputs):
            old=reference.quantize_packet(*inputs);new=candidate.quantize_packet(*inputs)
            assert equal(old,new),"Packet byte mismatch"
            layout=PacketLayout.make(4096,6,inputs[2].element_size())
            q,s,w,ids=layout.views(new);validate_views(q,s,w,ids)
            assert equal(w,inputs[1]) and equal(ids,inputs[2])
            return old,new
        def preallocated(module,ins):
            a,w,ids=ins;rows=a.shape[0];layout=PacketLayout.make(4096,6,ids.element_size())
            storage=torch.full((rows*layout.row_bytes+64,),165,device="cuda",dtype=torch.uint8)
            packet=storage[32:-32].view(rows,layout.row_bytes)
            compiled=module.warmup(4096,6,ids.element_size())
            def ptr(dtype,t,align=16):return make_ptr(dtype,t.data_ptr(),cute.AddressSpace.gmem,assumed_align=align)
            operands=(ptr(cutlass.BFloat16,a),ptr(cutlass.Uint8,w,1),ptr(cutlass.Uint8,ids,1),ptr(cutlass.Uint8,packet))
            def launch():
                if rows:compiled(*operands,rows,current_cuda_stream())
            return launch,packet,storage
        for id_bytes in (4,8):reference.warmup(4096,6,id_bytes);candidate.warmup(4096,6,id_bytes)
        # Every BF16 code takes the unchanged cvt.f32.bf16 instruction path.
        ins=list(make_inputs(16,8,1));ins[0].view(torch.uint16).copy_(torch.arange(65536,device="cuda",dtype=torch.int32).to(torch.uint16).reshape(16,4096))
        check_pair(ins);report["all_bf16_codes"]=True;save()
        rows_to_run=[0,1,17,128] if args.quick else manifest["gate_rows"]
        for rows in rows_to_run:
            for id_bytes in (4,8):
                ins=make_inputs(rows,id_bytes,rows+id_bytes);check_pair(ins)
                launches={};packets={};storage={}
                for label,module in (("reference",reference),("candidate",candidate)):
                    launches[label],packets[label],storage[label]=preallocated(module,ins)
                    launches[label]()
                torch.cuda.synchronize();assert equal(packets["reference"],packets["candidate"])
                for s in storage.values():assert bool(torch.all(s[:32]==165)) and bool(torch.all(s[-32:]==165))
                rec=dict(rows=rows,id_bytes=id_bytes,passed=True,guards=True,packet_bytes_equal=True,route_bits_preserved=True,graph_changed_inputs=False)
                if rows:
                    graphs={};outputs={}
                    for label,module in (("reference",reference),("candidate",candidate)):
                        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                        g=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g,stream=stream):outputs[label]=module.quantize_packet(*ins)
                        graphs[label]=g
                    for n in range(3):
                        fresh=make_inputs(rows,id_bytes,rows*13+id_bytes+n*211)
                        for dst,src in zip(ins,fresh):dst.copy_(src)
                        for g in graphs.values():g.replay()
                        torch.cuda.synchronize()
                        oracle=reference.quantize_packet(*ins)
                        assert equal(outputs["candidate"],oracle) and equal(outputs["reference"],oracle)
                    rec["graph_changed_inputs"]=True
                    samples={x:[] for x in launches}
                    for round_id in range(7):
                        order=("reference","candidate") if round_id%2==0 else ("candidate","reference")
                        for label in order:
                            for _ in range(3):launches[label]()
                            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                            start.record()
                            for _ in range(50):launches[label]()
                            end.record();end.synchronize();samples[label].append(start.elapsed_time(end)/50)
                    rec["kernel_timing_ms"]={x:statistics.median(v) for x,v in samples.items()}
                    rec["timing_samples_ms"]=samples
                    rec["isolated_speedup"]=rec["kernel_timing_ms"]["reference"]/rec["kernel_timing_ms"]["candidate"]
                report["cases"].append(rec);save();print(json.dumps(rec),flush=True)
        # Exercise the actual reviewed eager event/record_stream receipt in reverse receive order.
        overlay_path=ROOT.parent/"agrs_async_nightly/agrs_async_nightly.py"
        spec=importlib.util.spec_from_file_location("packet_vector_gate_receipts",overlay_path)
        overlay=importlib.util.module_from_spec(spec);sys.modules[spec.name]=overlay;spec.loader.exec_module(overlay)
        from types import SimpleNamespace as NS
        overlay._B=NS(torch=torch,current_stream=torch.cuda.current_stream,ub=NS(dbo_enabled=lambda:False))
        receipts=[];expected=[];streams=[torch.cuda.Stream(),torch.cuda.Stream()]
        for lane,stream in enumerate(streams):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                ins=make_inputs(129+lane,8,511+lane);packet=candidate.quantize_packet(*ins)
                expected.append(reference.quantize_packet(*ins))
                receipts.append(overlay._enqueue(lambda packet=packet:packet.clone(),(*ins,packet),ins[0].device))
        assert not any(x.joined for x in receipts)
        outputs={}
        for lane in (1,0):
            with torch.cuda.stream(streams[lane]):outputs[lane]=receipts[lane].receive()
        for stream in streams:torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        assert all(equal(outputs[i],expected[i]) for i in (0,1)) and all(x.joined for x in receipts)
        assert outputs[0].data_ptr()!=outputs[1].data_ptr()
        report["cross_stream_event_handoff"]=True
        report["status"]="quick_passed_not_qualified" if args.quick else "packet_vector_GPU_passed"
        report["passed"]=True;report["timing_contract"]="isolated producer kernel CUDA events; no collective or whole-model speed claim";save()
    except BaseException:
        report["status"]="failed";report["error"]=traceback.format_exc();save();raise
if __name__=="__main__":main()
