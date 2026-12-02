#!/usr/bin/env python3
"""CPU-only lease ownership and numerical gather-consumer regression."""
from pathlib import Path
import argparse
import json
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workspace_reuse_20261114.pool import ScratchPool
from workspace_reuse_20261114.moe_gather import _leaks_scratch

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    assert not torch.cuda.is_initialized()
    torch.manual_seed(31)
    pool=ScratchPool(max_cached_bytes=2**20,max_slots_per_key=2)
    # Three overlapping callers cannot alias active storage; the third falls back.
    a=pool.acquire(('owner',0),(4,8),torch.float32,'cpu',capacity_shape=(64,8))
    b=pool.acquire(('owner',0),(4,8),torch.float32,'cpu',capacity_shape=(64,8))
    assert a.tensor.data_ptr()!=b.tensor.data_ptr()
    a.tensor.fill_(3);b.tensor.fill_(5)
    assert pool.acquire(('owner',0),(4,8),torch.float32,'cpu',capacity_shape=(64,8)) is None
    old=a.tensor.data_ptr();a.release()
    c=pool.acquire(('owner',0),(32,8),torch.float32,'cpu',capacity_shape=(64,8))
    assert c.tensor.data_ptr()==old and bool(torch.all(b.tensor==5))
    assert _leaks_scratch((None,c.tensor),[c])
    assert not _leaks_scratch((None,c.tensor.clone()),[c])
    c.release();b.release()
    try:b.release();raise AssertionError('double release accepted')
    except RuntimeError:pass
    try:pool.acquire('x',(65,8),torch.float32,'cpu',capacity_shape=(64,8));raise AssertionError('overflow accepted')
    except ValueError:pass
    # Variable DP rows, top-k routing and output math versus fresh cat allocations.
    cases=[]
    for index,sizes in enumerate(((7,1,1,2),(1,1,1,2),(1,7,2,2),(1,1,2,15),(7,1,2,1),(1,1,2,1))):
        parts=[torch.randn(n,16) for n in sizes]
        ids=[torch.randint(0,64,(n,6),dtype=torch.int32) for n in sizes]
        weights=[torch.rand(n,6) for n in sizes]
        fresh=[torch.cat(tensors,0) for tensors in (parts,ids,weights)]
        leases=[]
        for role,tensor in enumerate(fresh):
            lease=pool.acquire(('gather',role),(sum(sizes),*tensor.shape[1:]),tensor.dtype,'cpu',capacity_shape=(64,*tensor.shape[1:]))
            lease.tensor.copy_(tensor);leases.append(lease)
        def consume(xs):
            return xs[0].float()*((xs[1].float()+1)*xs[2]).sum(-1,keepdim=True)
        expected=consume(fresh);actual=consume([x.tensor for x in leases])
        assert torch.equal(expected,actual)
        for lease in leases:lease.release()
        cases.append({'sizes':sizes,'max_error':float((actual-expected).abs().max())})
    assert pool.status()['active_leases']==0 and not torch.cuda.is_initialized()
    result={'passed':True,'gpu_actions':False,'cuda_initialized':False,'numerical_cases':cases,
            'active_lease_nonalias':True,'double_release_and_overflow_rejected':True,
            'returned_output_alias_guard':True,'pool':pool.status(),
            'limitation':'CPU verifies ownership and numerical consumers; CUDA stream waits, NCCL and capture require the GPU probe.'}
    with args.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
