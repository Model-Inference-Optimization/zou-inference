"""Root-only standalone stable cutoff primitive gate, inert by default."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import traceback

HERE=Path(__file__).resolve().parent
RESULTS=Path('/home/zoujiarui/aiinfra/task4/results')


def pins():
    for name,want in json.loads((HERE/'manifest.json').read_text())['files'].items():
        if sha256((HERE/name).read_bytes()).hexdigest()!=want:raise RuntimeError('Stable-tie package drift '+name)
    for name,want in json.loads((HERE/'native-pins.json').read_text()).items():
        p=Path(name)
        if sha256(p.read_bytes()).hexdigest()!=want['sha256']or p.stat().st_size!=want['bytes']:raise RuntimeError('Native stable selector source/binary drift')


def run(output):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0'or os.environ.get('WORLD_SIZE','1')!='1':raise RuntimeError('Root scheduled physicalGPU0 only')
    if output.exists()or not output.resolve().is_relative_to(RESULTS):raise RuntimeError('Fresh own results required')
    pins();output.mkdir()
    summary=dict(passed=False,status='starting',formal_eligible=False,full_model_quality_qualified=False,checks=[])
    def save(): (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    save()
    try:
        import torch
        from vllm import _custom_ops as ops
        from vllm.platforms import current_platform
        current_platform.import_kernels()
        import sys
        lib=Path(sys.modules['vllm._C_stable_libtorch'].__file__).resolve()
        summary['native_binary']=dict(path=str(lib),sha256=sha256(lib.read_bytes()).hexdigest())
        if str(lib)not in json.loads((HERE/'native-pins.json').read_text()):raise RuntimeError('Unpinned actual loadedbinary')
        if not torch._C._dispatch_has_kernel_for_dispatch_key('_C::top_k_per_row_prefill','CUDA'):raise RuntimeError('Actual selector CUDA kernel absent')
        torch.cuda.set_device(0)
        if torch.cuda.device_count()!=1 or torch.cuda.get_device_capability()!=(12,0):raise RuntimeError('One visible SM120 required')
        from kernel import native_then_repair,repair
        guard=1024
        def fixture(scores,starts,ends):
            n=scores.shape[0]
            ob=torch.full((guard+n*512+guard,),-31337,device='cuda',dtype=torch.int32)
            sb=torch.full((guard+n*4+guard,),-17171,device='cuda',dtype=torch.int32)
            return dict(x=scores,starts=starts,ends=ends,ob=ob,sb=sb,
                        out=ob[guard:guard+n*512].view(n,512),status=sb[guard:guard+n*4].view(n,4))
        def expected(d):
            n,w=d['x'].shape
            pos=torch.arange(w,device='cuda').expand(n,w)
            valid=(pos>=d['starts'][:,None])&(pos<d['ends'][:,None])
            score=torch.where(valid,d['x'],-torch.inf)
            ids=torch.argsort(score,dim=-1,descending=True,stable=True)
            # Valid -inf must precede invalid -inf without inventing a finite
            # score sentinel. Stable validity partition preserves score/ID order.
            order=torch.argsort(valid.gather(1,ids).to(torch.int32),dim=-1,descending=True,stable=True)
            ids=ids.gather(1,order)[:,:512]
            selected=valid.gather(1,ids)
            ids=torch.where(selected,ids-d['starts'][:,None],2147483647).to(torch.int32)
            return torch.where(torch.sort(ids,dim=-1).values==2147483647,-1,torch.sort(ids,dim=-1).values)
        def checked(d,label,oracle):
            torch.cuda.synchronize()
            good=bool(torch.equal(d['out'],oracle))and bool((d['status'][:,0]==0).all())
            guards=all(bool((b[:guard]==v).all()and(b[-guard:]==v).all())for b,v in [(d['ob'],-31337),(d['sb'],-17171)])
            summary['checks'].append(dict(case=label,exact_oracle=good,guards=guards,rows=d['x'].shape[0],width=d['x'].shape[1],ambiguous_rows=int(d['status'][:,1].sum())))
            save()
            if not good or not guards:
                torch.save({k:v.cpu()for k,v in d.items()},output/(label+'-failure.pt'));raise RuntimeError('Stable cutoff oracle/guard mismatch '+label)
        allcases=[]
        # Record the actual native mask/short-range contract, rather than
        # assuming -inf means invalid. The extent alone defines valid IDs.
        spans=[0,1,511,512,513,1024]
        x=torch.full((len(spans),2048),-torch.inf,device='cuda',dtype=torch.float32)
        starts=torch.full((len(spans),),7,device='cuda',dtype=torch.int32)
        ends=starts+torch.tensor(spans,device='cuda',dtype=torch.int32)
        probe=fixture(x,starts,ends)
        ops.top_k_per_row_prefill(x,starts,ends,probe['out'],len(spans),x.stride(0),x.stride(1),512)
        torch.cuda.synchronize();native=probe['out'].cpu().tolist();contract=[]
        for span,ids in zip(spans,native):
            selected=[i for i in ids if i>=0]
            good=len(selected)==min(span,512)and len(set(selected))==len(selected)and all(i<span for i in selected)and all(i>=0 or i==-1 for i in ids)
            contract.append(dict(start=7,extent=span,valid_selected=len(selected),padding=ids.count(-1),all_inf_scores=True,local_ID_contract=good))
            if not good:
                summary['native_mask_contract']=contract;save();torch.save(dict(logits=x.cpu(),starts=starts.cpu(),ends=ends.cpu(),native=probe['out'].cpu()),output/'native-mask-contract-failure.pt')
                raise RuntimeError('Actual native -inf/extent/local-ID contract differs; repair not qualified')
        summary['native_mask_contract']=contract;save()
        allcases.append(('all-inf-valid-extent',probe))
        for width in[513,1024,16384,65536]:
            n=4 if width<65536 else 2
            x=torch.randn((n,width),device='cuda',generator=torch.Generator(device='cuda').manual_seed(width+731))
            starts=torch.tensor([0,1,7,0][:n],device='cuda',dtype=torch.int32)
            ends=torch.full((n,),width,device='cuda',dtype=torch.int32)
            allcases.append(('random'+str(width),fixture(x,starts,ends)))
        x=torch.zeros((4,16384),device='cuda');x[0,:500]=2;x[0,500:1000]=1;x[1]=1;x[2,:512]=3;x[2,512:]=2;x[3,:600]=torch.inf
        allcases.append(('ties-zeros-infinity',fixture(x,torch.zeros(4,device='cuda',dtype=torch.int32),torch.full((4,),16384,device='cuda',dtype=torch.int32))))
        n=513;x=torch.randn((n,1024),device='cuda',generator=torch.Generator(device='cuda').manual_seed(1))
        ends=torch.arange(513,device='cuda',dtype=torch.int32);x.masked_fill_(torch.arange(1024,device='cuda')[None,:]>=ends[:,None],-torch.inf)
        allcases.append(('all-valid-tails0to512',fixture(x,torch.zeros(n,device='cuda',dtype=torch.int32),ends)))
        for label,d in allcases:
            frozen=d['x'].clone();oracle=expected(d);ptr=d['out'].data_ptr()
            for rep in range(3):
                native_then_repair(ops,d['x'],d['starts'],d['ends'],d['out'],d['status'])
                checked(d,label+'r'+str(rep),oracle)
                if not torch.equal(d['x'],frozen)or d['out'].data_ptr()!=ptr:raise RuntimeError('Input/pointer mutation')
        # Explicit NaN/invalid geometry is diagnosed, output never forged into pass.
        bad=next(d for label,d in allcases if label=='random1024');bad['x'][0,2]=float('nan');repair(bad['x'],bad['starts'],bad['ends'],bad['out'],bad['status']);torch.cuda.synchronize()
        if int(bad['status'][0,0])!=2:raise RuntimeError('NaN policy not reported')
        bad['x'][0,2]=0;bad['starts'][0]=-1;repair(bad['x'],bad['starts'],bad['ends'],bad['out'],bad['status']);torch.cuda.synchronize()
        if int(bad['status'][0,0])!=1:raise RuntimeError('Invalid geometry policy not reported')
        summary['checks'].append(dict(case='nan-and-invalidgeometry',failure_status_preserved=True));save()
        # Two independent streams/buffers; immutable code/native binary only shared.
        private=[];graphs=[];streams=[torch.cuda.Stream(),torch.cuda.Stream()]
        for i,stream in enumerate(streams):
            x=torch.zeros((4,1024),device='cuda');x[:,:500]=2;x[:,500:]=1
            d=fixture(x,torch.zeros(4,device='cuda',dtype=torch.int32),torch.full((4,),1024,device='cuda',dtype=torch.int32));private.append(d)
            with torch.cuda.stream(stream):
                native_then_repair(ops,d['x'],d['starts'],d['ends'],d['out'],d['status'])
            stream.synchronize();g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):native_then_repair(ops,d['x'],d['starts'],d['ends'],d['out'],d['status'])
            graphs.append(g)
        ptrsets=[{v.data_ptr()for v in d.values()if hasattr(v,'data_ptr')}for d in private]
        if ptrsets[0]&ptrsets[1]:raise RuntimeError('Private stream workspaces alias')
        for phase in[0,1]:
            oracles=[]
            for i,d in enumerate(private):
                d['x'].fill_(1);d['x'][:,i*17:i*17+500]=2+phase
                oracles.append(expected(d));d['out'].fill_(-999);d['status'].fill_(-999)
            torch.cuda.synchronize()
            for mode in['eager','graph']:
                events=[]
                for i,stream in enumerate(streams):
                    with torch.cuda.stream(stream):
                        if mode=='graph':graphs[i].replay()
                        else:native_then_repair(ops,private[i]['x'],private[i]['starts'],private[i]['ends'],private[i]['out'],private[i]['status'])
                        event=torch.cuda.Event();event.record();events.append(event)
                for event in events:event.synchronize()
                for i,d in enumerate(private):checked(d,'two-stream-'+mode+'-phase'+str(phase)+'s'+str(i),oracles[i])
        summary.update(passed=True,status='standalone-stable-cutoff-gate-passed',model_integrated=False,
                       scope='native selector + fixed-workspace cutoff repair primitive only; no model quality claim')
        save();return summary
    except BaseException:
        summary.update(status='failed',traceback=traceback.format_exc());save();raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-gpu',action='store_true');p.add_argument('--results',type=Path);a=p.parse_args()
    if not a.run_gpu:print(json.dumps(dict(run=False,CUDA_imported=False,model_integrated=False,physical_gpu=0,width_max=65536,fixed_workspace='rows×4int32status+nativeoutrows×512')))
    else:
        if a.results is None:raise ValueError('Explicit fresh output required')
        print(json.dumps(run(a.results),indent=2))
