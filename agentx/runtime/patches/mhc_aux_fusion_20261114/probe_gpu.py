"""Explicit GPU correctness/performance gate; root controls execution time."""
from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-gpu',action='store_true');ap.add_argument('--device-index',type=int,default=0);ap.add_argument('--rows',default='1,32,128,256,1137,4096,8192');ap.add_argument('--output-dir',required=True);args=ap.parse_args()
    if not args.run_gpu:raise SystemExit('Explicit --run-gpu required')
    import torch
    from vllm.model_executor.kernels.mhc.tilelang import mhc_post_tilelang
    from mhc_aux_fusion_20261114.kernel import post_mean
    from mhc_aux_fusion_20261114.overlay import verify_sources,HERE
    pins=verify_sources();torch.cuda.set_device(args.device_index);device=torch.device('cuda',args.device_index)
    torch.manual_seed(7531);cases=[];timings=[]
    def measure(fn,reps=8):
        for _ in range(3):fn()
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):fn()
        b.record();b.synchronize();return a.elapsed_time(b)/reps
    for rows in map(int,args.rows.split(',')):
        for mode in ('typical','cancellation'):
            x=torch.randn(rows,4096,device=device,dtype=torch.bfloat16)
            r=torch.randn(rows,4,4096,device=device,dtype=torch.bfloat16)
            p=torch.rand(rows,4,1,device=device,dtype=torch.float32)*2
            c=torch.softmax(torch.randn(rows,4,4,device=device),dim=1).contiguous()
            if mode=='cancellation':
                x.mul_(32);r[:,1].copy_(-r[:,0]);r[:,3].copy_(-r[:,2]);c.fill_(0.25);p[:,1].copy_(-p[:,0]);p[:,3].copy_(-p[:,2])
            ref=mhc_post_tilelang(x,r,p,c).mean(dim=1);out=post_mean(x,r,p,c)
            equal=torch.equal(ref,out);diff=(ref.float()-out.float()).abs()
            row={'rows':rows,'mode':mode,'bitwise':equal,'mismatches':int((ref!=out).sum().item()),'max_abs':float(diff.max().item()),'finite':bool(torch.isfinite(out).all().item())};cases.append(row);print(json.dumps(row),flush=True)
            if mode=='typical':
                a=measure(lambda:mhc_post_tilelang(x,r,p,c).mean(dim=1));b=measure(lambda:post_mean(x,r,p,c))
                t={'rows':rows,'native_ms':a,'fused_ms':b,'speedup':a/b,'avoided_intermediate_RW_bytes':2*rows*4*4096*2};timings.append(t);print(json.dumps(t),flush=True)
            del ref,out,diff,x,r,p,c
    # Functional CUDA Graph ownership: outputs remain graph-owned and stable.
    rows=256;x=torch.randn(rows,4096,device=device,dtype=torch.bfloat16);r=torch.randn(rows,4,4096,device=device,dtype=torch.bfloat16);p=torch.rand(rows,4,1,device=device);c=torch.rand(rows,4,4,device=device)
    for _ in range(3):post_mean(x,r,p,c)
    stream=torch.cuda.Stream(device=device);stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        post_mean(x,r,p,c)
    stream.synchronize();g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):captured=post_mean(x,r,p,c)
    g.replay();torch.cuda.synchronize();graph_equal=torch.equal(captured,mhc_post_tilelang(x,r,p,c).mean(dim=1))
    report={'passed':all(c['bitwise'] and c['finite'] for c in cases) and graph_equal,'cases':cases,'timings':timings,'graph_bitwise':graph_equal,'source_pins':pins,'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')},'device':torch.cuda.get_device_name(device),'gpu_qualified':True}
    d=Path(args.output_dir);d.mkdir(parents=True,exist_ok=True);(d/'evidence.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'passed':report['passed'],'graph_bitwise':graph_equal,'evidence':str(d/'evidence.json')}),flush=True)
    if not report['passed']:raise SystemExit(1)
if __name__=='__main__':main()
