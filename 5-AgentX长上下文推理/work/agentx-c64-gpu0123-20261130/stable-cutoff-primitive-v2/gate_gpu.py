"""Root-only native-once stable cutoff-tie primitive gate; no model/service."""
from hashlib import sha256
import argparse
import inspect
import json
import os
from pathlib import Path
import sys


def verify():
    root=Path(__file__).resolve().parent
    for name,want in json.loads((root/'source-pins.json').read_text()).items():
        p=Path(name)
        if sha256(p.read_bytes()).hexdigest()!=want:raise RuntimeError('Pinned native source/binary drift '+name)
    for name,want in json.loads((root/'manifest.json').read_text())['files'].items():
        if sha256((root/name).read_bytes()).hexdigest()!=want:raise RuntimeError('Stable tie package drift '+name)


def run(output):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3':raise RuntimeError('Explicit physicalGPU0123 mapping required')
    if output.exists():raise RuntimeError('Fresh output only')
    verify()
    import torch
    from vllm import _custom_ops as ops
    from kernel import stable_tie,validate_state
    from policy import classify
    torch.cuda.set_device(0)
    native_op=ops.top_k_per_row_prefill
    if getattr(native_op,'_task4_canonical_topk',False)or Path(inspect.getsourcefile(native_op)).resolve()!=Path(ops.__file__).resolve():
        raise RuntimeError('Unwrapped original native prefill selector required')
    checks=[]
    for extent in [1,127,511,512,513,1024,16384,65536]:
        for mode in ['random','allzero','cutoff_ties','neginf']:
            rows=2;start=7 if extent<65536 else 0;width=start+extent+3
            gen=torch.Generator(device='cuda').manual_seed(extent+75)
            logits=torch.randn((rows,width),device='cuda',dtype=torch.float32,generator=gen)
            if mode=='allzero':logits[:,start:start+extent]=0
            elif mode=='neginf':logits[:,start:start+extent]=-float('inf')
            elif mode=='cutoff_ties':
                logits[:,start:start+extent]=1
                logits[:,start:start+min(510,extent)]=2
            starts=torch.full((rows,),start,device='cuda',dtype=torch.int32)
            ends=torch.full((rows,),start+extent,device='cuda',dtype=torch.int32)
            original_logits=logits.clone();reference=None
            for rep in range(3):
                native=torch.empty((rows,512),device='cuda',dtype=torch.int32)
                native_op(logits,starts,ends,native,rows,logits.stride(0),1,512)
                original_native=native.clone()
                candidate,cutoff,state=stable_tie(logits,starts,ends,native,extent)
                validate_state(state)
                assert torch.equal(logits,original_logits)and torch.equal(native,original_native)
                for row in range(rows):
                    scores=logits[row,start:start+extent]
                    expected=torch.argsort(scores,descending=True,stable=True)[:min(512,extent)].sort().values.to(torch.int32)
                    if extent<512:expected=torch.cat([expected,torch.full((512-extent,),-1,device='cuda',dtype=torch.int32)])
                    assert torch.equal(candidate[row],expected)
                    sem=classify(scores.cpu().tolist(),native[row].cpu().tolist())
                    assert candidate[row].cpu().tolist()==sem['chosen']
                    changed=set(native[row].cpu().tolist())^set(candidate[row].cpu().tolist())
                    assert all(i==-1 or scores[i].item()==cutoff[row].item()for i in changed)
                if reference is None:reference=candidate.clone()
                else:assert torch.equal(candidate,reference)
            checks.append(dict(extent=extent,start=start,width=width,mode=mode,repeats=3,
                exact_stable_score_id_reference=True,strictly_higher_preserved=True,
                only_cutoff_tie_members_may_change=True,inputs_unchanged=True))
    # Graph repeat of the two candidate kernels (native output already captured).
    aux=torch.cuda.Stream()
    with torch.cuda.stream(aux):
        c,co,st=stable_tie(logits,starts,ends,native,65536)
    aux.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=aux):
        cg,cog,stg=stable_tie(logits,starts,ends,native,65536)
    for _ in range(3):graph.replay()
    torch.cuda.synchronize();validate_state(stg);assert torch.equal(cg,c)
    result=dict(passed=True,checks=checks,graph_repeats=3,
        candidate_changes_tie_membership=True,native_selector_calls_per_case_repeat=1,
        numerical_limits_unchanged=dict(relative_l2_max=.03,cosine_min=.999),
        model_quality_qualified=False,formal_eligible=False,
        scope='standalone deterministic tie selection primitive; no causal model claim or service integration')
    with output.open('x')as f:json.dump(result,f,indent=2)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print(json.dumps(dict(run=False,GPU_used=False,requires='root explicit --run --output after GPU scheduling')))
    elif a.output is None:raise ValueError('Fresh explicit output required')
    else:print(json.dumps(run(a.output),indent=2))
