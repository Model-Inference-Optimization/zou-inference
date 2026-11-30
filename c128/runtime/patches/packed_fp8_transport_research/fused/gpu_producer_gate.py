"""Real GPU native-quant vs fused-packet bitwise gate. Never starts/stops a service."""
from __future__ import annotations
import argparse,ast,hashlib,importlib.util,json,os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if not args.run_gpu:
        for path in HERE.glob("*.py"):ast.parse(path.read_text())
        print(json.dumps({"cpu_check":True,"gpu_executed":False,"oracle":"actual qualified native source_quant.quantize on GPU"}))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="4":
        raise ValueError("This isolated producer gate requires explicitly allocated physical GPU4")
    if args.output is None or not args.output.resolve().is_relative_to(HERE) or args.output.exists():
        raise ValueError("Use a new JSON output path under fused/")
    import torch
    from packed_fp8_transport_research.fused.packet_layout import PacketLayout,validate_views
    from packed_fp8_transport_research.fused.source_quant_packet import quantize_packet,warmup
    native_path=HERE.parents[1]/"agrs_fp8_research/source_quant.py"
    spec=importlib.util.spec_from_file_location("task3_fused_native_quant_oracle",native_path)
    native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native)
    device=torch.device("cuda",0)
    torch.cuda.set_device(device)
    records=[]
    def inputs(rows,id_dtype):
        a=torch.randn((rows,4096),device=device,dtype=torch.bfloat16)*.75
        if rows:
            a[0,:32]=0
            a[0,32:64]=-0.0
            a[0,64:96]=torch.finfo(torch.bfloat16).max
            a[0,96:128]=torch.finfo(torch.bfloat16).tiny
        weights=torch.empty((rows,6),device=device,dtype=torch.float32)
        ids=torch.empty((rows,6),device=device,dtype=id_dtype)
        for index,tensor in enumerate((weights,ids)):
            raw=tensor.view(torch.uint8)
            raw.copy_((torch.arange(raw.numel(),device=device,dtype=torch.int64).reshape(raw.shape)+index*37).to(torch.uint8))
        return a,weights,ids
    def check(packet,ins):
        a,weights,ids=ins
        layout=PacketLayout.make(4096,6,ids.element_size())
        q,s,w,i=layout.views(packet)
        validate_views(q,s,w,i)
        nq,ns=native.quantize(a)
        for actual,expected in ((q,nq),(s,ns),(w,weights),(i,ids)):
            assert actual.shape==expected.shape and actual.dtype==expected.dtype
            assert torch.equal(actual.view(torch.uint8),expected.view(torch.uint8))
        padding=torch.ones(layout.row_bytes,device=device,dtype=torch.bool)
        for off,width in ((0,4096),(layout.scale_offset,128),(layout.weight_offset,24),(layout.id_offset,6*ids.element_size())):
            padding[off:off+width]=False
        assert not torch.count_nonzero(packet[:,padding]).item()
        assert all(x.untyped_storage().data_ptr()==packet.untyped_storage().data_ptr() for x in (q,s,w,i))
    native.warmup()
    for rows in (0,1,3,32,128):
        for dt in (torch.int32,torch.int64):
            warmup(4096,6,torch.empty((),dtype=dt).element_size())
            ins=inputs(rows,dt);packet=quantize_packet(*ins);check(packet,ins)
            if rows:
                graph=torch.cuda.CUDAGraph()
                stream=torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.graph(graph,stream=stream):
                    captured=quantize_packet(*ins)
                fresh=inputs(rows,dt)
                for target,source in zip(ins,fresh):target.copy_(source)
                graph.replay();torch.cuda.synchronize()
                check(captured,ins)
                streams=[torch.cuda.Stream(),torch.cuda.Stream()]
                multi=[inputs(rows,dt),inputs(rows,dt)]
                pending=[]
                for stream,item in zip(streams,multi):
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):pending.append(quantize_packet(*item))
                for stream in streams:torch.cuda.current_stream().wait_stream(stream)
                for packet,item in zip(pending,multi):check(packet,item)
                assert pending[0].data_ptr()!=pending[1].data_ptr()
            records.append({"rows":rows,"id_dtype":str(dt),"payload_scale_bit_exact":True,
                            "route_bits_preserved":True,"alignment_gaps_zero":True,
                            "graph_changed_inputs":bool(rows),"two_stream_isolation":bool(rows)})
    record={"passed":True,"actual_GPU_quant_bitwise":True,"source_oracle":str(native_path),
            "native_source_sha256":hashlib.sha256(native_path.read_bytes()).hexdigest(),
            "producer_sha256":hashlib.sha256((HERE/"source_quant_packet.py").read_bytes()).hexdigest(),
            "cases":records,"consumer_MoE_GPU_qualified":False,"fullmodel_qualified":False}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f:json.dump(record,f,indent=2)
    print(json.dumps(record))
if __name__=="__main__":main()
