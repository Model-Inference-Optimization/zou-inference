#!/usr/bin/env python3
"""Four-rank GPU numerical gate. Root owns scheduling; this file never starts a service."""
from pathlib import Path
import argparse
import json
import os
import sys
import torch
import torch.distributed as dist
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workspace_reuse_20261114 import moe_gather
from gather_capacity_20261114.overlay import install as install_bestfit

class ProbePyNccl:
    disabled=False
    def group_start(self):pass
    def group_end(self):pass
    def all_gather(self,out,inp):
        dist.all_gather_into_tensor(out,inp)
    def all_gatherv(self,out,inp,sizes):
        offset=0
        for source,n in enumerate(sizes):
            view=out[offset:offset+n]
            if dist.get_rank()==source:view.copy_(inp)
            dist.broadcast(view,src=source)
            offset+=n

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--run-gpu',action='store_true');args=parser.parse_args()
    if not args.run_gpu or os.environ.get('CUDA_VISIBLE_DEVICES')!='4,5,6,7' or int(os.environ.get('WORLD_SIZE','0'))!=4:
        raise RuntimeError('Root-owned explicit --run-gpu with physical GPUs4-7 and four ranks required')
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
    dist.init_process_group('nccl');device=torch.device('cuda',rank)
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    original=CudaCommunicator.all_gatherv
    moe_gather.install(max_rows=32768,max_cached_bytes=64*1024**2)
    install_bestfit(max_cached_bytes=64*1024**2)
    comm=object.__new__(CudaCommunicator)
    comm.world_size=4;comm.rank_in_group=rank;comm.pynccl_comm=ProbePyNccl()
    comm.unique_name='task3-numerical-probe';comm._can_use_aiter_ag_rs=lambda sizes:False
    producer=torch.cuda.Stream(device=device);consumer=torch.cuda.Stream(device=device)
    vectors=((4220,127,119,1140),(128,123,116,1140),(127,4216,1140,1140),
             (126,4220,1140,1140),(124,128,1137,8056),(4220,125,1136,377),
             (128,114,1140,118),(128,4206,1140,4212),(128,128,128,128))
    cases=[];retained=[]
    for step,sizes in enumerate(vectors):
        torch.manual_seed(700+rank+step*4)
        n=sizes[rank]
        inputs=[torch.randn(n,16,device=device,dtype=torch.bfloat16),
                torch.rand(n,6,device=device,dtype=torch.float32),
                torch.randint(0,64,(n,6),device=device,dtype=torch.int32)]
        scope=moe_gather._Scope((step%2,0));token=moe_gather._scope.set(scope)
        try:
            input_stream = torch.cuda.current_stream(device)
            with torch.cuda.stream(producer):
                producer.wait_stream(input_stream)
                pooled=comm.all_gatherv(inputs,0,list(sizes))
                fresh=original(comm,inputs,0,list(sizes))
            consumer.wait_stream(producer)
            with torch.cuda.stream(consumer):
                differences=[(a!=b).count_nonzero() for a,b in zip(pooled,fresh)]
                consume=lambda xs:xs[0].float()*((xs[2].float()+1)*xs[1]).sum(-1,keepdim=True)
                actual=consume(pooled).clone();expected=consume(fresh)
                err=(actual-expected).abs().max()
                # Retain outputs across later scratch overwrites.
                retained.append((actual,expected.clone()))
                for lease in scope.leases:lease.release(consumer)
            consumer.synchronize()
            assert all(int(x.item())==0 for x in differences)
            assert float(err.item())==0
            cases.append({'sizes':list(sizes),'mismatches':0,'consumer_error':0})
        finally:moe_gather._scope.reset(token)
    torch.cuda.synchronize()
    assert all(torch.equal(a,b) for a,b in retained)
    assert moe_gather.status()['pool']['active_leases']==0
    assert moe_gather.status()['pool']['cross_stream_waits']>0
    result={'passed':True,'rank':rank,'cases':cases,'retained_outputs_intact':True,
            'status':moe_gather.status(),
            'limitation':'NCCL probe transport uses dist broadcast/allgather but exercises the installed overlay and cross-stream pool. A real B12X formal model run is still required; this is not a throughput score.'}
    path=Path(str(args.output)+f'.rank{rank}.json')
    with path.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    if rank==0:print(json.dumps(result,indent=2))
    dist.destroy_process_group()

if __name__=='__main__':main()
