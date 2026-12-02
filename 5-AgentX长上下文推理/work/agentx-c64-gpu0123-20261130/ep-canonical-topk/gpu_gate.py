"""Root-only GPU primitive gate. Does nothing unless --run is explicit."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path


def run(output):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0,1,2,3':
        raise RuntimeError('Physical0123 only')
    # No model/HTTP/process operations; root runs only after its GPU gate permits.
    import torch
    from vllm import _custom_ops as ops
    from canonical.kernel import sort512
    from canonical.install import wrap
    device='cuda:0';torch.cuda.set_device(0)
    original=ops.top_k_per_row_prefill
    candidate=wrap(original,sort512)
    checks=[]
    for rows,width in [(0,513),(1,513),(4,513),(64,1024),(129,16384)]:
        generator=torch.Generator(device=device).manual_seed(42+rows+width)
        logits=torch.randn((rows,width),device=device,dtype=torch.float32,generator=generator)
        starts=torch.zeros(rows,device=device,dtype=torch.int32)
        ends=torch.full((rows,),width,device=device,dtype=torch.int32)
        inp=logits.clone();baseline=None
        for rep in range(6 if rows else 0):
            raw=torch.empty((rows,512),device=device,dtype=torch.int32)
            original(logits,starts,ends,raw,rows,logits.stride(0),logits.stride(1),512)
            before=raw.clone();ptr=raw.data_ptr();sort512(raw)
            oracle=torch.sort(before,dim=-1).values
            assert torch.equal(raw,oracle)and raw.data_ptr()==ptr and torch.equal(logits,inp)
            if baseline is None:baseline=raw.clone()
            else:assert torch.equal(raw,baseline)
        if not rows:
            empty=torch.empty((0,512),device=device,dtype=torch.int32)
            sort512(empty)
        if rows:
            # Actual combined wrapper, original selector once then same output.
            out=torch.full((rows,512),-1,device=device,dtype=torch.int32)
            candidate(logits,starts,ends,out,rows,logits.stride(0),logits.stride(1),512)
            assert torch.equal(out,baseline)
            graph=torch.cuda.CUDAGraph()
            stream=torch.cuda.Stream()
            with torch.cuda.stream(stream):sort512(out)
            stream.synchronize()
            with torch.cuda.graph(graph,stream=stream):sort512(out)
            for _ in range(3):graph.replay()
            torch.cuda.synchronize();assert torch.equal(out,baseline)
        checks.append(dict(rows=rows,width=width,repeats=6,membership_preserved=True,canonical_repeat_exact=True,input_unchanged=True,graph=bool(rows)))
    for valid in [0,1,127,511,512]:
        ids=torch.cat([torch.arange(valid,device=device,dtype=torch.int32),torch.full((512-valid,),-1,device=device,dtype=torch.int32)])
        perm=torch.randperm(512,device=device);base=torch.full((3,640),-31337,device=device,dtype=torch.int32);view=base[:,64:576]
        view.copy_(ids[perm].expand(3,-1));sort512(view)
        expected=ids.expand(3,-1)
        assert torch.equal(view,expected)and bool(torch.all(base[:,:64]==-31337))and bool(torch.all(base[:,576:]==-31337))
        checks.append(dict(padding_valid=valid,strided=True,guards=True,membership_preserved=True))
    report=dict(passed=True,checks=checks,gpu='physical0 via explicit0123 mapping',
                numerical_model_quality_qualified=False,formal_eligible=False,
                scope='canonical selected-index primitive only, no model quality claim')
    with output.open('x')as f:json.dump(report,f,indent=2)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print(json.dumps(dict(run=False,GPU_used=False,requires='root explicit --run --output, GPU0123 gate')))
    else:
        if a.output is None:raise ValueError('Fresh explicit output required')
        print(json.dumps(run(a.output),indent=2))
