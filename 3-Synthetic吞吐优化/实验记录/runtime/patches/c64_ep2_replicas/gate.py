from pathlib import Path
import os,json,hashlib,statistics,argparse
R=Path(__file__).resolve().parents[3]
def main():
 p=argparse.ArgumentParser();p.add_argument('run_id');args=p.parse_args();O=R/'results'/args.run_id
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1' and os.environ.get('WORLD_SIZE')=='2'
 assert not os.environ.get('TASK4_RUNTIME') and not os.environ.get('PYTHONPATH')
 import torch,torch.distributed as dist
 from datetime import timedelta
 torch.set_num_threads(2);torch.set_num_interop_threads(1);rank=int(os.environ['RANK']);torch.cuda.set_device(rank);dev=torch.device('cuda',rank)
 dist.init_process_group('gloo',timeout=timedelta(seconds=180))
 from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
 comm=PyNcclCommunicator(dist.group.WORLD,device=dev)
 from b12x.moe import fused_moe as f
 from vllm.model_executor.layers.fused_moe import b12x as vb
 from vllm.model_executor.layers.fused_moe.activation import MoEActivation
 from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig,FusedMoEParallelConfig,FusedMoEQuantConfig,FusedMoEQuantDesc,RoutingMethodType
 from adapter import PairB12xEPExperts
 H,I,E=4096,2048,256;torch.manual_seed(29031)
 w1=torch.randint(0,256,(E,2*I,H//2),dtype=torch.uint8,device=dev);w2=torch.randint(0,256,(E,H,I//2),dtype=torch.uint8,device=dev)
 for w in [w1,w2]:
  m=w&0x77;n=(m|m>>1|m>>2)&0x11;w.bitwise_and_(0x77|(n<<3))
 def prep(w1,w2):
  e=w1.shape[0];ones=torch.ones(e,device=dev)
  plan=f.plan_weights(quant_modes='w4a8_mx',source_format='fp4_e8m0_k32',activation='silu',params_dtype=torch.bfloat16,num_experts=e,hidden_size=H,intermediate_size=I,w13_layout='w31')
  return f.prepare_weights(plan=plan,w1_fp4=w1,w2_fp4=w2,w1_blockscale=torch.full((e,2*I,H//32),120,dtype=torch.uint8,device=dev),w2_blockscale=torch.full((e,H,I//32),120,dtype=torch.uint8,device=dev),w1_global_scale=ones,w2_global_scale=ones,a1_gscale=ones,a2_gscale=ones,params_dtype=torch.bfloat16)
 local=prep(w1[rank*128:(rank+1)*128].clone(),w2[rank*128:(rank+1)*128].clone());whole=prep(w1,w2);del w1,w2
 mapping=torch.full((256,),-1,dtype=torch.int32,device=dev);mapping[rank*128:(rank+1)*128]=torch.arange(128,device=dev,dtype=torch.int32)
 pc=FusedMoEParallelConfig(tp_size=1,pcp_size=1,dp_size=1,ep_size=2,tp_rank=0,pcp_rank=0,dp_rank=0,ep_rank=rank,sp_size=1,use_ep=True,all2all_backend='allgather_reducescatter',enable_eplb=False)
 mc=FusedMoEConfig(num_experts=256,num_logical_experts=256,experts_per_token=6,num_local_experts=128,hidden_dim=H,intermediate_size=I,activation=MoEActivation.SILU,device=dev,routing_method=RoutingMethodType.DeepseekV4,moe_parallel_config=pc,in_dtype=torch.bfloat16,router_logits_dtype=torch.float32)
 qc=FusedMoEQuantConfig(_a1=FusedMoEQuantDesc(dtype='mxfp8'),_a2=FusedMoEQuantDesc(dtype='mxfp8'),_w1=FusedMoEQuantDesc(dtype='mxfp4'),_w2=FusedMoEQuantDesc(dtype='mxfp4'))
 expert=PairB12xEPExperts(mc,qc);expert._prepared_experts=local;expert._set_expert_map(mapping,128,production=True)
 empty=torch.empty(0,dtype=torch.uint8,device=dev);stream=torch.cuda.Stream();records=[]
 def metric(a,b):
  x=a.float().flatten();y=b.float().flatten();rel=float((x-y).norm()/y.norm().clamp_min(1e-20));cos=float(torch.dot(x,y)/(x.norm()*y.norm()).clamp_min(1e-20)) if bool(torch.count_nonzero(y)) else float(torch.equal(a,b))
  return {'relL2':rel,'cosine':cos,'finite':bool(torch.isfinite(x).all()),'passed':bool(torch.isfinite(x).all()) and rel<=.03 and cos>=.999}
 for rows in [1,5,16,40,80,160,320]:
  for dt in [torch.int32,torch.int64]:
   a=torch.empty((rows,H),device=dev,dtype=torch.bfloat16);weights=torch.empty((rows,6),device=dev,dtype=torch.float32);ids=torch.empty((rows,6),device=dev,dtype=dt);partial=torch.empty_like(a);out=torch.empty_like(a);ref=torch.empty_like(a)
   shapes=expert.workspace_shapes(rows,H,H,6,256,128,None,MoEActivation.SILU);ws1=torch.empty(shapes[0],dtype=torch.bfloat16,device=dev);ws2=torch.empty(shapes[1],dtype=torch.bfloat16,device=dev)
   fullplan=f.plan(f.Caps(max_tokens=rows,num_topk=6,device=dev,weight_plan=whole.plan,core_token_counts=(rows,),route_num_experts=0,quant_mode='w4a8_mx',deterministic_output=False,frozen=True));scratch=torch.empty((vb._b12x_scratch_nbytes(fullplan),),device=dev,dtype=torch.uint8)
   expert._plan(tokens=rows,topk=6,activation=MoEActivation.SILU)
   def candidate():
    expert.apply(partial,a,empty,empty,weights,ids,MoEActivation.SILU,256,mapping,None,None,ws1,ws2,None,False)
    comm.all_reduce(partial,out,stream=stream)
   def baseline():vb._run_b12x_moe_plan(plan=fullplan,scratch=scratch,hidden_states=a,prepared=whole,topk_weights=weights,topk_ids=ids,output=ref,unit_scale_contract=False)
   g=torch.Generator(device='cpu').manual_seed(501+rows)
   def fill(seed,route):
    gen=torch.Generator(device='cpu').manual_seed(seed);a.copy_(torch.randn((rows,H),generator=gen).to(torch.bfloat16)*(.25 if route!='zero' else 0));w=torch.rand((rows,6),generator=gen);w/=w.sum(-1,keepdim=True);weights.copy_(w)
    rid=torch.rand((rows,256),generator=gen).topk(6,-1).indices
    if route=='left':rid=rid%128
    if route=='right':rid=128+rid%128
    ids.copy_(rid.to(dt))
   fill(100,'random');torch.cuda.synchronize()
   with torch.cuda.stream(stream):candidate();baseline()
   stream.synchronize();cg=torch.cuda.CUDAGraph();bg=torch.cuda.CUDAGraph()
   with torch.cuda.graph(cg,stream=stream):candidate()
   with torch.cuda.graph(bg,stream=stream):baseline()
   checks=[]
   for gen in range(2):
    for route in ['random','left','right','zero']:
     fill(777+gen*31,route);before=[t.clone() for t in [a,weights,ids]];torch.cuda.synchronize()
     for mode in ['eager','graph']:
      with torch.cuda.stream(stream):
       candidate() if mode=='eager' else cg.replay();baseline() if mode=='eager' else bg.replay()
      stream.synchronize();m=metric(out,ref);immutable=all(torch.equal(x,y) for x,y in zip([a,weights,ids],before));m.update(route=route,generation=gen,mode=mode,immutable=immutable);m['passed'] &= immutable;checks.append(m)
   allok=[None]*2;dist.all_gather_object(allok,all(x['passed'] for x in checks));record={'rank':rank,'rows':rows,'dtype':str(dt),'checks':checks,'all_rank_pass':all(allok),'reference':'original completeE256 B12X sameunquantizedinput,allweights;candidateE128partition plusNCCLSUM','independent_dequant_oracle':False}
   with (O/f'rank{rank}.jsonl').open('a') as handle:handle.write(json.dumps(record)+'\n')
   assert all(allok),'EP2 numeric gate failed';records.append(record)
   if rank==0:print(json.dumps({'rows':rows,'dtype':str(dt),'passed':True,'max_rel':max(x['relL2'] for x in checks)}),flush=True)
   del cg,bg,a,weights,ids,partial,out,ref,ws1,ws2,scratch;torch.cuda.synchronize();dist.barrier()
 recs=[None]*2;dist.all_gather_object(recs,records)
 if rank==0:(O/'summary.json').write_text(json.dumps({'passed':True,'gpus':[0,1],'records_by_rank':recs,'full_model_qualified':False,'independent_dequant_oracle':False},indent=2))
 dist.destroy_process_group()
if __name__=='__main__':main()
