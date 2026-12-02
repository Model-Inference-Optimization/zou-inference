"""Root-only persistent+repair gate; default inert, no model/service actions."""
import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
from decode_contracts import PRIMITIVE,KERNEL_SHA,require,width_bound

HERE=Path(__file__).resolve().parent


def run(directory):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')in('0','0,1,2,3'),'Explicit physicalGPU0/0123 only')
    for name,h in json.loads((HERE/'manifest.json').read_text())['files'].items():
        require(sha256((HERE/name).read_bytes()).hexdigest()==h,'Actual decode gate package drift '+name)
    directory.mkdir(exist_ok=False)
    global torch
    import torch
    torch.cuda.set_device(0)
    from vllm.platforms import current_platform
    current_platform.import_kernels()
    pins=json.loads((HERE/'native-pins.json').read_text())
    for p,e in pins.items():require(sha256(Path(p).read_bytes()).hexdigest()==e['sha256'],'Actual native source/binary drift '+p)
    module=sys.modules.get('vllm._C_stable_libtorch');require(module is not None,'Actual stablelib importer')
    binary=Path(module.__file__).resolve()
    require(str(binary)in pins and binary==Path(module.__spec__.origin).resolve(),'Actual loaded binary origin')
    require(current_platform.is_device_capability_family(120),'ExactSM120 gate only')
    require(any(str(binary)in line and '(deleted)'not in line for line in Path('/proc/self/maps').read_text().splitlines()),'Actually mapped native binary')
    require(torch._C._dispatch_has_kernel_for_dispatch_key('_C::persistent_topk','CUDA'),'Persistent CUDA kernel registered')
    from repair import load,repair
    kernel=load();native=torch.ops._C.persistent_topk
    report=dict(status='running',passed=False,checks=[],model_integrated=False,formal_eligible=False,
        parent_kernel_sha256=KERNEL_SHA,native_binary=dict(path=str(binary),sha256=pins[str(binary)]['sha256']))
    def save():(directory/'summary.json').write_text(json.dumps(report,indent=2))
    def guarded(n,w,dtype,value):
        b=torch.full((n+2,w),value,device='cuda',dtype=dtype);return b,b[1:-1]
    def guards(b,v):require(bool((b[0]==v).all()and(b[-1]==v).all()),'Private guard corrupted')
    def oracle(logits,ends,out,status):
        require(not bool(torch.any(status[:,0]!=0)),'Repair failure status preserved')
        expected=[]
        for row,end in enumerate(ends.cpu().tolist()):
            ids=torch.argsort(logits[row,:end],descending=True,stable=True)[:512].sort().values.to(torch.int32)
            expected.append(torch.cat([ids,torch.full((512-len(ids),),-1,device='cuda',dtype=torch.int32)]))
        require(torch.equal(out,torch.stack(expected)),'Exact stable-score/id oracle mismatch')
    save()
    try:
        # Full model reservation width81920 with true active prefixes, plus
        # full81920 EXTENDED JIT qualification. All real final columns retained.
        for extent in (513,1024,16384,32768,65536,81920):
            for mode in ('random','ties','zeros'):
                rows=1 if extent==81920 else 32
                gen=torch.Generator(device='cuda').manual_seed(extent+731)
                logits=torch.randn((rows,81920),device='cuda',dtype=torch.float32,generator=gen)
                if mode=='zeros':logits.zero_()
                if mode=='ties':logits.fill_(1);logits[:,:500]=2
                # Real last column is the unique maximum, detecting off-by-one.
                logits[:,extent-1]=100.;logits[:,extent:]=123456.
                ends=torch.full((rows,),extent,device='cuda',dtype=torch.int32)
                if rows>1:ends[:5]=torch.tensor([0,1,511,512,extent-1],device='cuda',dtype=torch.int32)
                starts=torch.zeros(rows,device='cuda',dtype=torch.int32)
                ob,out=guarded(rows,512,torch.int32,-17171);sb,status=guarded(rows,4,torch.int32,-17171)
                wb,ws=guarded(1,1048576,torch.uint8,173);ws=ws.reshape(-1);ws.zero_()
                bound=width_bound(81920,extent*4);view=logits[:,:bound];reference=None
                original=logits.clone()
                for rep in range(3):
                    native(logits,ends,out,ws,512,extent*4) # Same uncompressed host max as actual caller.
                    before=out.clone()
                    repair(kernel,view,starts,ends,out,status)
                    oracle(view,ends,out,status);guards(ob,-17171);guards(sb,-17171);guards(wb,173)
                    require(torch.equal(logits,original),'Original logits modified')
                    if reference is None:reference=out.clone()
                    else:require(torch.equal(out,reference),'Repaired membership not repeat-exact')
                torch.save(dict(extent=extent,mode=mode,logits=logits.cpu(),ends=ends.cpu(),native=before.cpu(),
                    repaired=out.cpu(),status=status.cpu()),directory/f'extent{extent}-{mode}-raw.pt')
                report['checks'].append(dict(extent=extent,padded_width=81920,bound=bound,rows=rows,mode=mode,repeats=3,
                    exact_oracle=True,guards=True,last_real_column_retained=True))
                save()
        # Device ends beyond a narrowed safe bound must fail, never be clipped.
        badlogits=torch.zeros((1,81920),device='cuda',dtype=torch.float32)
        badstarts=torch.zeros(1,device='cuda',dtype=torch.int32)
        badends=torch.tensor([514],device='cuda',dtype=torch.int32)
        badout=torch.arange(512,device='cuda',dtype=torch.int32).unsqueeze(0)
        badstatus=torch.zeros((1,4),device='cuda',dtype=torch.int32)
        repair(kernel,badlogits[:,:513],badstarts,badends,badout,badstatus)
        require(int(badstatus[0,0].item())==1,'Out-of-bound row end must preserve geometryfailure')
        # Native _row_ends forms: exact Bxnext_n and flattened rows are views.
        streams=[torch.cuda.Stream(),torch.cuda.Stream()];holders=[]
        for i,stream in enumerate(streams):
            logits=torch.zeros((32,81920),device='cuda',dtype=torch.float32);logits[:,i*100:i*100+500]=2.
            active=65536 if i==0 else 81920
            ends=torch.full((32,),active,device='cuda',dtype=torch.int32);starts=torch.zeros_like(ends)
            ob,out=guarded(32,512,torch.int32,-17171);sb,status=guarded(32,4,torch.int32,-17171)
            wb,ws=guarded(1,1048576,torch.uint8,173);ws=ws.reshape(-1);ws.zero_();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                native(logits,ends,out,ws,512,327680);repair(kernel,logits,starts,ends,out,status)
            stream.synchronize();oracle(logits,ends,out,status)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                native(logits,ends,out,ws,512,327680);repair(kernel,logits,starts,ends,out,status)
            holders.append((stream,logits,ends,starts,ob,out,sb,status,wb,ws,graph,active))
        require(holders[0][9].data_ptr()!=holders[1][9].data_ptr(),'Private native workspaces must differ')
        for phase in (0,1,0):
            for i,(stream,logits,ends,starts,ob,out,sb,status,wb,ws,graph,active)in enumerate(holders):
                with torch.cuda.stream(stream):
                    logits.fill_(1.);logits[:,(i+phase)*100:(i+phase)*100+500]=2.
                    ends.fill_(65536 if(i+phase)%2==0 else 81920)
                    graph.replay()
            torch.cuda.synchronize()
            for stream,logits,ends,starts,ob,out,sb,status,wb,ws,graph,active in holders:
                oracle(logits,ends,out,status);guards(ob,-17171);guards(sb,-17171);guards(wb,173)
        report.update(status='stable-decode-primitive-passed',passed=True,cases=len(report['checks']),
            two_private_graph_streams=True,fullwidth81920_tested=True,fullwidth81920_graph_tested=True,dynamic_rowends_graph_tested=True,bound_violation_failed=True,
            model_integrated=False,formal_eligible=False)
        save();return report
    except BaseException as error:
        report.update(status='failed',error=str(error),traceback=traceback.format_exc());save()
        if 'logits'in locals():torch.save(dict(logits=logits.cpu(),ends=ends.cpu(),out=out.cpu(),status=status.cpu()),directory/'failure-raw.pt')
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-gpu',action='store_true');p.add_argument('--results',type=Path);a=p.parse_args()
    if not a.run_gpu:print(json.dumps(dict(run=False,GPU_used=False)))
    elif a.results is None:raise ValueError('Fresh results required')
    else:print(json.dumps(run(a.results),indent=2))
