"""Root-owned four-rank TP4/DP1 EP probe. No checkpoint or service involved.

Identical activations/routes on every rank, local E64/I2048 contributions,
exactly one BF16 AllReduce, compared with whole E256/I2048 native reference.
This probe qualifies adapter math and one-AR composition, not fullmodel loading.
"""
from __future__ import annotations
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
import traceback

CASES={'verify192':(192,'random'),'decode64':(64,'random'),
       'short7':(7,'random'),'owner0':(17,'owner0'),
       'invalid':(19,'invalid'),'mixed_invalid':(31,'mixed'),
       'positive_oob':(23,'positive_oob'),'zero':(0,'random')}

def ownership(experts,rank,layout):
    return list(range(rank*experts//4,(rank+1)*experts//4)) if layout=='linear' else list(range(rank,experts,4))

def self_test():
    for layout in ('linear','round_robin'):
        parts=[ownership(256,r,layout) for r in range(4)]
        assert sorted(sum(parts,[]))==list(range(256))
        for gid in range(256):assert sum(gid in x for x in parts)==1
    assert sum(n>0 for n,_ in CASES.values())==7
    print(json.dumps({'cpu_contract':'PASS','GPU_initialized':False,'cases':list(CASES)}))

def main(args,data):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='4,5,6,7' or os.environ.get('CUDA_DEVICE_ORDER')!='PCI_BUS_ID':
        raise RuntimeError('Explicit physicalGPU4–7 in PCI order required')
    if int(os.environ.get('WORLD_SIZE','0'))!=4:raise RuntimeError('Four torchrun ranks required')
    if os.environ.get('PROSE_ENABLE_B12X_TP4_EP','0')!='0':raise RuntimeError('Probe imports adapter directly; keep startup optin=0')
    import torch
    import torch.distributed as dist
    from b12x.moe import fused_moe
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    import tp4_ep_adapter as adapter
    import tp4_ep_bootstrap as bootstrap
    bootstrap.validate_sources()
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);device=torch.device('cuda',rank)
    if torch.cuda.get_device_properties(device).major!=12:raise RuntimeError('SM120 family required')
    dist.init_process_group('nccl',device_id=device,timeout=timedelta(seconds=240))
    E,H,I,K=256,4096,2048,6
    owned=ownership(E,rank,args.layout)
    mapping=torch.full((E,),-1,dtype=torch.int32,device=device)
    mapping[torch.tensor(owned,dtype=torch.int64,device=device)]=torch.arange(E//4,dtype=torch.int32,device=device)
    torch.manual_seed(17031)
    w1=torch.randint(0,256,(E,2*I,H//2),dtype=torch.uint8,device=device)
    w2=torch.randint(0,256,(E,H,I//2),dtype=torch.uint8,device=device)
    for packed in (w1,w2):
        magnitude=packed & 0x77;nonzero=(magnitude | magnitude>>1 | magnitude>>2)&0x11
        packed.bitwise_and_(0x77 | (nonzero<<3))
    def prepare(ids):
        n=len(ids);index=torch.tensor(ids,dtype=torch.int64,device=device)
        weight_plan=fused_moe.plan_weights(quant_modes='w4a8_mx',source_format='fp4_e8m0_k32',activation='silu',
            params_dtype=torch.bfloat16,num_experts=n,hidden_size=H,intermediate_size=I,w13_layout='w31')
        ones=torch.ones(n,dtype=torch.float32,device=device)
        return fused_moe.prepare_weights(plan=weight_plan,w1_fp4=w1.index_select(0,index),w2_fp4=w2.index_select(0,index),
            w1_blockscale=torch.full((n,2*I,H//32),120,dtype=torch.uint8,device=device),
            w2_blockscale=torch.full((n,H,I//32),120,dtype=torch.uint8,device=device),
            w1_global_scale=ones,w2_global_scale=ones,a1_gscale=ones,a2_gscale=ones,params_dtype=torch.bfloat16)
    local=prepare(owned);whole=prepare(list(range(E))) if rank==0 else None;del w1,w2
    experts=adapter.make_numerical_test_experts(local,mapping,topk=K)
    assert experts.moe_config.moe_parallel_config.dp_size==1
    assert not experts.moe_config.moe_parallel_config.use_all2all_kernels
    empty=torch.empty(0,dtype=torch.uint8,device=device)
    data.update(geometry={'globalE':E,'localE':E//4,'H':H,'I':I,'topk':K},layout=args.layout,
                native_pins=len(bootstrap.PINS),native_input_collectives=0,output_allreduce_per_call=1)
    def metrics(reference,actual):
        ref,out=reference.float(),actual.float()
        both_zero=not torch.count_nonzero(ref).item() and not torch.count_nonzero(out).item()
        return dict(relative_l2=float((ref-out).norm()/ref.norm().clamp_min(1e-8)),
            cosine=1.0 if both_zero else float(torch.nn.functional.cosine_similarity(ref.flatten(),out.flatten(),dim=0)),
            max_abs=float((ref-out).abs().max()) if ref.numel() else 0.0,finite=bool(torch.isfinite(out).all()))
    for index,(name,(tokens,kind)) in enumerate(CASES.items()):
        if not tokens:
            x=torch.empty((0,H),dtype=torch.bfloat16,device=device);ids=torch.empty((0,K),dtype=torch.int32,device=device)
            weights=torch.empty((0,K),dtype=torch.float32,device=device);out=torch.empty_like(x)
            experts.apply(out,x,empty,empty,weights,ids,MoEActivation.SILU,E,mapping,None,None,empty,empty,None,False)
            if rank==0:data['cases'].append(dict(case=name,rows=0,empty_adapter='PASS',collective='skipped',graph='skipped'))
            continue
        generator=torch.Generator(device=device).manual_seed(7300+index)
        x=torch.randn((tokens,H),device=device,generator=generator,dtype=torch.bfloat16)*0.25
        ids=torch.stack([torch.randperm(E,generator=generator,device=device)[:K] for _ in range(tokens)]).to(torch.int32)
        weights=torch.rand((tokens,K),generator=generator,device=device);weights/=weights.sum(-1,keepdim=True)
        if kind=='owner0':ids.copy_(torch.tensor(ownership(E,0,args.layout)[:K],device=device,dtype=torch.int32).expand(tokens,-1))
        elif kind=='invalid':ids.fill_(-1)
        elif kind=='mixed':ids[:,-1]=-1;weights[:,-1]=0
        elif kind=='positive_oob':ids[:,-1]=E+7;ids[:,-2]=-3
        out=torch.empty_like(x);reduced=torch.empty_like(x)
        shapes=experts.workspace_shapes(tokens,2*I,H,K,E,E//4,None,MoEActivation.SILU)
        w13=torch.empty(shapes[0],dtype=torch.bfloat16,device=device)
        wspace=torch.empty(shapes[1],dtype=torch.bfloat16,device=device)
        def partial():
            experts.apply(out,x,empty,empty,weights,ids,MoEActivation.SILU,E,mapping,None,None,w13,wspace,None,False)
        def combined():
            partial();reduced.copy_(out);dist.all_reduce(reduced,op=dist.ReduceOp.SUM)
        partial();out.fill_(float('nan'));wspace.fill_(float('nan'));partial()
        if kind=='invalid' or(kind=='owner0' and rank!=0):assert torch.count_nonzero(out).item()==0,'Nonowner partial not exactly zero'
        ref=torch.empty_like(x);plan=None;scratch=None
        if rank==0:
            plan=fused_moe.plan(fused_moe.Caps(max_tokens=tokens,num_topk=K,device=device,weight_plan=whole.plan,
                core_token_counts=(tokens,),route_num_experts=0,quant_mode='w4a8_mx',frozen=True,deterministic_output=False))
            scratch=torch.empty(plan.scratch_specs()[0].shape,dtype=torch.uint8,device=device)
        def reference():
            valid=(ids>=0)&(ids<E)
            canonical=torch.where(valid,ids,torch.full_like(ids,-1))
            canonical_weights=torch.where(valid,weights,torch.zeros_like(weights))
            binding=fused_moe.bind(plan,scratch=scratch,a=x,experts=whole,topk_weights=canonical_weights,topk_ids=canonical,output=ref,input_scales_static=True)
            fused_moe.run(binding=binding)
        def check(tag):
            if rank==0:reference()
            dist.broadcast(ref,0)
            result=metrics(ref,reduced);result.update(tag=tag)
            if not result['finite'] or result['relative_l2']>0.03 or result['cosine']<0.999:raise RuntimeError('Numerical gate failed: '+str(result))
            return result
        combined();checks=[check('eager')]
        for _ in range(3):combined()
        torch.cuda.synchronize();dist.barrier()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):combined()
        graph.replay();torch.cuda.synchronize();checks.append(check('graph'))
        x.copy_(torch.randn(x.shape,device=device,generator=generator,dtype=torch.bfloat16)*0.25)
        ids.copy_(torch.where((ids>=0)&(ids<E),(ids+E//4)%E,ids))
        weights.copy_(torch.rand(weights.shape,device=device,generator=generator));weights/=weights.sum(-1,keepdim=True)
        graph.replay();torch.cuda.synchronize();checks.append(check('changed_inputs_routes_weights_graph'))
        durations=[]
        for _ in range(5):
            dist.barrier();start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for __ in range(args.replays):graph.replay()
            end.record();end.synchronize();durations.append(start.elapsed_time(end)*1000/args.replays)
        all_times=[None]*4;dist.all_gather_object(all_times,durations)
        if rank==0:data['cases'].append(dict(case=name,rows=tokens,checks=checks,times_us_by_rank=all_times,
            slowest_rank_median_us=statistics.median(max(x[j] for x in all_times) for j in range(5))))
    data['phase']='completed'
    if rank==0:args.out.write_text(json.dumps(data,indent=2)+'\n');print(json.dumps(data),flush=True)
    dist.destroy_process_group()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--run-gpu',action='store_true')
    p.add_argument('--layout',choices=['linear','round_robin'],default='linear');p.add_argument('--out',type=Path);p.add_argument('--replays',type=int,default=11)
    args=p.parse_args()
    if args.self_test:self_test()
    elif not args.run_gpu:raise SystemExit('Explicit --run-gpu required')
    else:
        if args.out is None or args.out.exists():raise SystemExit('New --out path required')
        data=dict(phase='initializing',started=time.time(),cases=[])
        try:main(args,data)
        except BaseException as error:
            rank=int(os.environ.get('LOCAL_RANK','0'));data.update(phase='failed',error=str(error),traceback=traceback.format_exc())
            args.out.with_name(args.out.stem+f'-rank{rank}-failed.json').write_text(json.dumps(data,indent=2)+'\n');raise
