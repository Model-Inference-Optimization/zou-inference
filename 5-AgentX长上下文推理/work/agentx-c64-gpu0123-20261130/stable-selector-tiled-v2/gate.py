"""Bounded root-only standalone original-selector/tiled-repair screen."""
import hashlib, importlib.util, json, os
from pathlib import Path
import statistics, time, traceback

HERE = Path(__file__).resolve().parent
W = Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130')
OUT = W.parents[1] / 'results/stable-selector-tiled-v2-20261130T1440'


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '0'
    OUT.mkdir()
    report = dict(passed=False, complete=False, cases=[], timings=[], physical_gpus=[0],
                  formal_eligible=False, service_modified=False, started=time.time(),
                  sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
    def save(): (OUT/'summary.json').write_text(json.dumps(report, indent=2))
    save()
    try:
        import torch
        from vllm.platforms import current_platform
        current_platform.import_kernels()
        import kernel as candidate
        from vllm.triton_utils import triton
        original = W/'stable-cutoff-primitive-v2/kernel.py'
        assert hashlib.sha256(original.read_bytes()).hexdigest() == '1781bf3c56e4f989e348fe814fb1b0747a342251da5f63ed4403fe4cbcd0d7bf'
        spec=importlib.util.spec_from_file_location('original_repair',original)
        parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
        torch.cuda.set_device(0)
        def native(logits,starts,ends,out):
            torch.ops._C.top_k_per_row_prefill(logits, starts, ends, out,
                logits.shape[0], logits.stride(0), logits.stride(1), 512)
        def oracle(logits,starts,ends,out):
            rows=[]
            for r,(lo,hi) in enumerate(zip(starts.cpu().tolist(),ends.cpu().tolist())):
                ids=torch.argsort(logits[r,lo:hi],descending=True,stable=True)[:512].sort().values.to(torch.int32)
                rows.append(torch.cat([ids,torch.full((512-len(ids),),-1,device='cuda',dtype=torch.int32)]))
            assert torch.equal(torch.stack(rows),out)
        for width in [513,4096,32768,81920]:
            for mode in ['random','ties','zero','neginf','posinf']:
                n=8;gen=torch.Generator(device='cuda').manual_seed(width+731)
                logits=torch.randn((n,width),device='cuda',generator=gen)
                if mode=='ties': logits.fill_(1.);logits[:,:500]=2.
                if mode=='zero':logits.zero_()
                if mode=='neginf':logits.fill_(-float('inf'))
                if mode=='posinf':logits.fill_(float('inf'))
                starts=torch.tensor([0,0,0,0,0,1,1,0],device='cuda',dtype=torch.int32)
                ends=torch.tensor([0,1,511,512,513,min(1025,width),width,width],device='cuda',dtype=torch.int32)
                outbase=torch.full((n+2,512),-17171,device='cuda',dtype=torch.int32);out=outbase[1:-1]
                statusbase=torch.full((n+2,4),-17171,device='cuda',dtype=torch.int32);status=statusbase[1:-1]
                buffers=candidate.allocate(n,width,'cuda');before=logits.clone()
                for repeat in range(3):
                    for b in buffers:b.fill_(13+repeat)
                    native(logits,starts,ends,out)
                    ref=out.clone();rs=torch.empty_like(status)
                    parent._repair[(n,)](logits,starts,ends,ref,rs,width,logits.stride(0),1,triton.next_power_of_2(width),num_warps=8)
                    candidate.repair(logits,starts,ends,out,status,buffers)
                    torch.cuda.synchronize()
                    assert torch.equal(status,rs) and torch.equal(out,ref)
                    assert torch.equal(logits,before)
                    assert (outbase[[0,-1]]==-17171).all().item() and (statusbase[[0,-1]]==-17171).all().item()
                    oracle(logits,starts,ends,out)
                torch.save(dict(logits=logits.cpu(),starts=starts.cpu(),ends=ends.cpu(),out=out.cpu(),status=status.cpu()),OUT/f'{width}-{mode}.pt')
                report['cases'].append(dict(width=width,mode=mode,passed=True,repeats=3,exact_parent=True,exact_oracle=True,poison=True,guards=True));save()
        # Same graph, private streams, changing native selection and row ends.
        holders=[]
        for lane in range(2):
            n,width=32,81920
            logits=torch.zeros((n,width),device='cuda');starts=torch.zeros(n,device='cuda',dtype=torch.int32)
            ends=torch.full((n,),65536,device='cuda',dtype=torch.int32)
            out=torch.empty((n,512),device='cuda',dtype=torch.int32);status=torch.empty((n,4),device='cuda',dtype=torch.int32)
            buffers=candidate.allocate(n,width,'cuda');stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):native(logits,starts,ends,out);candidate.repair(logits,starts,ends,out,status,buffers)
            stream.synchronize();g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):native(logits,starts,ends,out);candidate.repair(logits,starts,ends,out,status,buffers)
            holders.append((stream,g,logits,starts,ends,out,status,buffers))
        assert all(a.data_ptr()!=b.data_ptr() for a,b in zip(holders[0][-1],holders[1][-1]))
        for phase in [0,1,0]:
            for lane,(stream,g,logits,starts,ends,out,status,buffers) in enumerate(holders):
                with torch.cuda.stream(stream):
                    logits.fill_(1.);logits[:,(phase+lane)*700:(phase+lane)*700+500]=2.
                    ends.fill_(65536 if (lane+phase)%2==0 else 81920);g.replay()
            torch.cuda.synchronize()
            for stream,g,logits,starts,ends,out,status,buffers in holders:
                oracle(logits,starts,ends,out);assert (status[:,0]==0).all().item()
        report['private_graphs_changed_inputs']=True;save()
        # Explicit errors must stay errors; no repair of malformed selections.
        for mode in ['nan','geometry','duplicate','missing']:
            logits=torch.zeros((1,1024),device='cuda');starts=torch.zeros(1,device='cuda',dtype=torch.int32);ends=torch.full((1,),1024,device='cuda',dtype=torch.int32)
            out=torch.arange(512,device='cuda',dtype=torch.int32).reshape(1,512);status=torch.empty((1,4),device='cuda',dtype=torch.int32)
            if mode=='nan':logits[0,900]=float('nan')
            if mode=='geometry':ends.fill_(1025)
            if mode=='duplicate':out[0,1]=0
            if mode=='missing':out[0,-1]=-1
            candidate.repair(logits,starts,ends,out,status,candidate.allocate(1,1024,'cuda'));torch.cuda.synchronize()
            code=int(status[0,0]);assert code==dict(nan=2,geometry=1,duplicate=3,missing=3)[mode]
            report['cases'].append(dict(error_control=mode,code=code,passed=True));save()
        # Parent-equivalent stale positive invalid short padding and error priority.
        for length,lo in [(0,0),(1,0),(1,17),(511,7)]:
            logits=torch.zeros((1,1024),device='cuda');starts=torch.tensor([lo],device='cuda',dtype=torch.int32);ends=torch.tensor([lo+length],device='cuda',dtype=torch.int32)
            out=torch.full((1,512),-1,device='cuda',dtype=torch.int32)
            if length:out[0,:length]=torch.arange(length,device='cuda',dtype=torch.int32)
            out[0,length]=777
            ref=out.clone();status=torch.empty((1,4),device='cuda',dtype=torch.int32);rs=torch.empty_like(status)
            parent._repair[(1,)](logits,starts,ends,ref,rs,1024,1024,1,1024,num_warps=8)
            candidate.repair(logits,starts,ends,out,status,candidate.allocate(1,1024,'cuda'));torch.cuda.synchronize()
            assert torch.equal(out,ref) and torch.equal(status,rs)
            report['cases'].append(dict(stale_positive_padding=True,extent=length,start=lo,passed=True));save()
        logits=torch.zeros((1,1024),device='cuda');logits[0,900]=float('nan');starts=torch.zeros(1,device='cuda',dtype=torch.int32);ends=torch.full((1,),1024,device='cuda',dtype=torch.int32)
        out=torch.arange(512,device='cuda',dtype=torch.int32).reshape(1,512);out[0,1]=0
        ref=out.clone();status=torch.empty((1,4),device='cuda',dtype=torch.int32);rs=torch.empty_like(status)
        parent._repair[(1,)](logits,starts,ends,ref,rs,1024,1024,1,1024,num_warps=8)
        candidate.repair(logits,starts,ends,out,status,candidate.allocate(1,1024,'cuda'));torch.cuda.synchronize()
        assert torch.equal(out,ref)and torch.equal(status,rs)and int(status[0,0])==2
        report['cases'].append(dict(nan_and_duplicate_priority=True,passed=True));save()
        for n,width,extent,mode in [(6,81920,16384,'random'),(32,81920,65536,'random'),(192,81920,65536,'random'),(32,81920,81920,'ties'),(1024,32768,32768,'random'),(1024,32768,32768,'ties')]:
            logits=torch.randn((n,width),device='cuda');starts=torch.zeros(n,device='cuda',dtype=torch.int32);ends=torch.full((n,),extent,device='cuda',dtype=torch.int32)
            if mode=='ties':logits.fill_(1.);logits[:,:500]=2.
            out=torch.empty((n,512),device='cuda',dtype=torch.int32);status=torch.empty((n,4),device='cuda',dtype=torch.int32);buffers=candidate.allocate(n,width,'cuda')
            native(logits,starts,ends,out);candidate.repair(logits,starts,ends,out,status,buffers);torch.cuda.synchronize()
            samples=[]
            for rep in range(5):
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record()
                for i in range(50):candidate.repair(logits,starts,ends,out,status,buffers)
                b.record();b.synchronize();samples.append(a.elapsed_time(b)/50)
            report['timings'].append(dict(rows=n,width=width,extent=extent,mode=mode,median_ms=statistics.median(samples),samples_ms=samples));save()
        report.update(passed=True,complete=True,ended=time.time());save()
    except BaseException as e:
        report.update(error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),ended=time.time());save();raise
    print(json.dumps(report),flush=True)


if __name__=='__main__':run()
