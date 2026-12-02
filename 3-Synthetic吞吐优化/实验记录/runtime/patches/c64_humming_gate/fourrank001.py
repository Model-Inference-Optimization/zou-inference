#!/usr/bin/env python3
"""Unrun four-rank native Humming BF16AG/MXFP8MoE/BF16RS gate.
Only root schedules physical0-3. No service/benchmark or installed-source edits.
"""
from pathlib import Path
import argparse,ast,contextlib,functools,hashlib,importlib.util,json,os,statistics,sys,time,traceback
from datetime import timedelta
H,I,E,G,K=4096,2048,64,256,6
ROOT=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
COMMON=ROOT/'runtime/patches/c64_humming_gate/gate002.py'
COMMON_SHA='4f438fd9e17519ef5b0338e6c2cb6ced5eb9422ef6fa5cee8c70f6d607429545'
EXTRA_PINS={
 'vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py':'7c1b41fbfe1a78cab47be466cb152a450fec5e9557d47ad8172e2df8c3d81f8a',
 'vllm/distributed/device_communicators/all2all.py':'6742f0a423c98cdef2e73b808d84c6773271f4738a6ebab356dd21b2f241b5dc',
 'vllm/distributed/parallel_state.py':'911f94e284851c49fa5acd3ba3457583657b8d1661d2f886413901061d87a784',
 'vllm/forward_context.py':'0e87c0dbfa2dbcf7e8557e194d7c914238137328a174ea698a3c1b74465440b6'}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def parse_shapes(s):
 a=[tuple(map(int,x.split(','))) for x in s.split(';')]
 assert a and all(len(v)==4 and min(v)>0 and max(v)<=4175 for v in a)
 assert len(set(a))==len(a)
 return a

def cpu_check(args):
 shapes=parse_shapes(args.shapes);assert 'torch' not in sys.modules
 ast.parse(Path(__file__).read_text())
 for c in shapes:
  selected=[sum(c[:r])+i for r in range(4) for i in range(min(args.oracle_rows,c[r]))]
  assert len(set(selected))==len(selected)
  assert max(selected)<sum(c)
  partition=[list(range(r*64,(r+1)*64)) for r in range(4)]
  assert sorted(sum(partition,[]))==list(range(256))
 print(json.dumps({'CPU_shape_check':True,'shapes':shapes,'torch_imported':False,'GPU_tested':False}))

def run(args):
 assert args.run_gpu and os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3'
 assert int(os.environ.get('WORLD_SIZE','0'))==int(os.environ.get('LOCAL_WORLD_SIZE','0'))==4
 assert os.environ.get('TASK4_RUNTIME') in (None,'0') and not os.environ.get('PYTHONPATH')
 assert not any(k.startswith('TASK3_') for k in os.environ)
 assert not os.environ.get('VLLM_HUMMING_INPUT_QUANT_CONFIG')
 assert os.environ.get('TRITON_INTERPRET')!='1'
 for k in ('HUMMING_CACHE_DIR','HUMMING_TMP_DIR','TRITON_CACHE_DIR'):
  assert os.environ.get(k) and Path(os.environ[k]).resolve().is_relative_to(ROOT/'runtime/cache')
 assert args.output.resolve().is_relative_to(ROOT/'results')
 rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);assert rank==local and rank in range(4)
 # Root controller checks allocation idle BEFORE torchrun. Do not inspect/kill
 # siblings here: by design they are already starting on the same four GPUs.
 assert sha(COMMON)==COMMON_SHA,'Independent recipe helper drift'
 spec=importlib.util.spec_from_file_location('_c64_humming_recipe002',COMMON);common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
 assert not args.output.joinpath(f'rank{rank}.jsonl').exists()
 args.output.mkdir(parents=True,exist_ok=True)
 handle=(args.output/f'rank{rank}.jsonl').open('x',buffering=1)
 report={'passed':False,'rank':rank,'physical_GPU':rank,'scope':'nativeDP4EP4twoLaneSameStreamFullMoEChain,notDBOthreads/model/score','records':[],'script_sha256':sha(__file__),'common_sha256':COMMON_SHA}
 def emit(stage,**kw):
  x={'rank':rank,'stage':stage,**kw};handle.write(json.dumps(x)+'\n')
  if rank==0:print(json.dumps(x),flush=True)
 stack=contextlib.ExitStack();initialized=False
 try:
  import torch,torch.distributed as dist,vllm
  S=Path(vllm.__file__).resolve().parent.parent
  for name,digest in {**common.PINS,**EXTRA_PINS}.items():
   if digest is None:raise RuntimeError('Unpinned source '+name)
   assert sha(S/name)==digest,'Native source drift '+name
  torch.set_num_threads(args.cpu_threads);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
  report['CPU_recipe_selftest']=common.cpu_recipe_selftest(torch)
  torch.cuda.set_device(local);dev=torch.device('cuda',local);prop=torch.cuda.get_device_properties(dev);assert (prop.major,prop.minor)==(12,0)
  from vllm.config import ParallelConfig,SchedulerConfig,VllmConfig,set_current_vllm_config
  from vllm.distributed.parallel_state import init_distributed_environment,initialize_model_parallel,destroy_model_parallel,destroy_distributed_environment,get_dp_group,get_ep_group,get_tp_group
  from vllm.forward_context import DPMetadata,ForwardContext,override_forward_context
  from vllm.v1.worker.workspace import init_workspace_manager,use_workspace_lane
  from vllm.model_executor.layers.fused_moe.activation import MoEActivation
  from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig,FusedMoEParallelConfig,RoutingMethodType
  from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import MoEPrepareAndFinalizeNaiveDPEPModular
  from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingGroupedExperts
  from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend,select_deepseek_v4_mxfp4_moe_backend,convert_weight_to_mxfp4_moe_kernel_format,make_mxfp4_moe_quant_config
  from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
  vcfg=VllmConfig(scheduler_config=SchedulerConfig(max_model_len=327680,is_encoder_decoder=False,max_num_batched_tokens=8576,max_num_seqs=32),parallel_config=ParallelConfig(tensor_parallel_size=1,pipeline_parallel_size=1,data_parallel_size=4,data_parallel_rank=rank,enable_expert_parallel=True,all2all_backend='allgather_reducescatter',distributed_executor_backend='external_launcher',disable_custom_all_reduce=True))
  stack.enter_context(set_current_vllm_config(vcfg))
  init_distributed_environment(world_size=4,rank=rank,local_rank=local,backend='nccl',timeout=timedelta(seconds=args.timeout));initialized=True
  initialize_model_parallel(backend='nccl');torch.cuda.current_stream()
  assert (get_tp_group().world_size,get_dp_group().world_size,get_ep_group().world_size)==(1,4,4)
  assert get_dp_group().rank_in_group==get_ep_group().rank_in_group==rank
  assert type(get_ep_group().device_communicator.all2all_manager).__name__=='AgRsAll2AllManager'
  cpu_group=get_dp_group().cpu_group
  def coordinated(stage,fn):
   try:value=fn();error=None
   except BaseException:error=traceback.format_exc();value=None
   allerr=[None]*4;dist.all_gather_object(allerr,error,group=cpu_group)
   if any(allerr):
    emit('coordinated_failure',at=stage,errors=allerr)
    raise RuntimeError('Gate failed '+stage+' '+str(allerr))
   return value
  init_workspace_manager(dev,num_ubatches=1,num_lanes=2)
  config=json.loads((args.model/'config.json').read_text());assert config['swiglu_limit']==10.0
  index=json.loads((args.model/'model.safetensors.index.json').read_text())['weight_map']
  host={k:[] for k in ('w13','w2','s13','s2')};inventory=[];start=rank*64
  for eid in range(start,start+E):
   parts={}
   for mat in ('w1','w3','w2'):
    parts[mat]={}
    for field in ('weight','scale'):
     key=f'layers.0.ffn.experts.{eid}.{mat}.{field}';raw,sp=common.raw_tensor(args.model,index,key)
     assert sp['dtype'] in (('I8','U8') if field=='weight' else ('F8_E8M0',))
     parts[mat][field]=torch.frombuffer(bytearray(raw),dtype=torch.uint8).reshape(sp['shape']).clone()
     inventory.append({'key':key,'shape':sp['shape'],'dtype':sp['dtype'],'sha256':hashlib.sha256(raw).hexdigest()})
   host['w13'].append(torch.cat([parts['w1']['weight'],parts['w3']['weight']],0));host['s13'].append(torch.cat([parts['w1']['scale'],parts['w3']['scale']],0));host['w2'].append(parts['w2']['weight']);host['s2'].append(parts['w2']['scale'])
  host={k:torch.stack(v).contiguous() for k,v in host.items()};hostsha={k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in host.items()}
  assert host['w13'].shape==(E,I*2,H//2) and host['w2'].shape==(E,H,I//2)
  mapping=torch.full((G,),-1,dtype=torch.int32,device=dev);mapping[start:start+E]=torch.arange(E,dtype=torch.int32,device=dev)
  pc=FusedMoEParallelConfig(tp_size=1,pcp_size=1,dp_size=4,ep_size=4,tp_rank=0,pcp_rank=0,dp_rank=rank,ep_rank=rank,sp_size=1,use_ep=True,all2all_backend='allgather_reducescatter',enable_eplb=False)
  shapes=sorted(parse_shapes(args.shapes),key=sum,reverse=True);maxglobal=max(map(sum,shapes))
  mc=FusedMoEConfig(num_experts=G,num_logical_experts=G,experts_per_token=K,num_local_experts=E,hidden_dim=H,intermediate_size=I,activation=MoEActivation.SILU,device=dev,routing_method=RoutingMethodType.DeepseekV4,moe_parallel_config=pc,in_dtype=torch.bfloat16,router_logits_dtype=torch.float32,moe_backend='humming',swiglu_limit=10.,max_num_tokens=maxglobal)
  layer=torch.nn.Module();layer.moe_config=mc;layer.params_dtype=torch.bfloat16;layer.num_experts=E;layer.global_num_experts=G;layer.layer_name='model.layers.0.ffn.experts';layer.activation=MoEActivation.SILU;layer.swiglu_limit=10.;layer.apply_router_weight_on_input=False;layer.expert_map=mapping
  for attr,key in [('w13_weight','w13'),('w2_weight','w2'),('w13_weight_scale','s13'),('w2_weight_scale','s2')]:layer.register_parameter(attr,torch.nn.Parameter(host[key].to(dev).clone(),requires_grad=False))
  backend,selected=select_deepseek_v4_mxfp4_moe_backend(mc);assert backend==Mxfp4MoeBackend.HUMMING and selected is HummingGroupedExperts
  convert_weight_to_mxfp4_moe_kernel_format(backend,layer,layer.w13_weight,layer.w2_weight,layer.w13_weight_scale,layer.w2_weight_scale,activation=MoEActivation.SILU,activation_key=kMxfp8Dynamic)
  quant=make_mxfp4_moe_quant_config(backend,layer.w13_weight_scale,layer.w2_weight_scale,swiglu_limit=10.,layer=layer)
  for c in layer.humming_configs.values():assert c.a_dtype.num_bits==8 and c.b_dtype.num_bits==4 and c.input_scale_group_size==c.weight_scale_group_size==32 and not c.pad_shape_n and not c.pad_shape_k
  experts=[HummingGroupedExperts(mc,quant) for _ in range(2)];pfs=[MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=4) for _ in range(2)]
  assert all(ex.expects_unquantized_inputs and ex.activation_config.clamp_limit==10. for ex in experts)
  report.update(native_pins={**common.PINS,**EXTRA_PINS},weights_inventory=inventory,host_sha256=hostsha,backend=selected.__name__,humming_config={k:str(v) for k,v in layer.humming_configs.items()},full_model_quality_established=False)
  emit('constructed',start_expert=start,E=E,topk=K,clamp=10,backend=selected.__name__,nativeBF16dispatch=True)
  @contextlib.contextmanager
  def lanecontext(lane,counts):
   meta=DPMetadata(torch.tensor(counts,dtype=torch.int32,device='cpu'))
   ctx=ForwardContext(no_compile_layers={},attn_metadata={},slot_mapping={},dp_metadata=meta)
   with use_workspace_lane(lane),meta.sp_local_sizes(sequence_parallel_size=1),override_forward_context(ctx):yield
  def guard(shape):
   n=1
   for v in shape:n*=v
   raw=torch.full((n+4096,),7,dtype=torch.bfloat16,device=dev);return raw,raw[2048:-2048].view(shape)
  def metric(a,b):
   x=a.float().flatten();y=b.float().flatten();zero=bool(torch.count_nonzero(y)==0);norm=y.norm()
   return {'relative_l2':float((x-y).norm()/norm.clamp_min(1e-20)),'cosine':float(torch.dot(x,y)/(x.norm()*norm).clamp_min(1e-20)) if not zero else float(torch.equal(x,y)),'max_abs':float((x-y).abs().max()),'finite':bool(torch.isfinite(x).all()),'reference_zero':zero,'actual_exact_zero':bool(torch.count_nonzero(x)==0)}
  def passed(m,rel=args.rel,cos=args.cos):return m['finite'] and (m['actual_exact_zero'] if m['reference_zero'] else m['relative_l2']<=rel and m['cosine']>=cos)
  lut=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],dtype=torch.float32)
  def expand(p,s):
   nib=torch.stack([p&15,p>>4],-1).reshape(p.shape[0],p.shape[1]*2).long();return lut[nib]*torch.exp2(s.float()-127).repeat_interleave(32,1)
  @functools.lru_cache(maxsize=64)
  def expanded(eid):return expand(host['w13'][eid],host['s13'][eid]),expand(host['w2'][eid],host['s2'][eid])
  def oracle(x,ids,w,quantized):
   localids=ids.long()-start;out=torch.zeros((len(x),H),dtype=torch.float32);clamps=0
   xx=common.cpu_mxfp8_qdq(torch,x,'humming') if quantized else x.float()
   for eid in sorted(set(localids[(localids>=0)&(localids<E)].flatten().tolist())):
    active=(localids==eid).any(1);a,b=expanded(eid);z=xx[active]@a.T
    if quantized:z=z.to(torch.bfloat16).float()
    g,u=z[:,:I],z[:,I:];clamps+=int(((g>10)|(u.abs()>10)).sum())
    inter=torch.nn.functional.silu(g.clamp(max=10))*u.clamp(-10,10)
    if quantized:inter=common.cpu_mxfp8_qdq(torch,inter,'humming')
    down=inter@b.T
    if quantized:down=down.to(torch.bfloat16).float()
    out[active]+=down*(w*(localids==eid)).sum(1)[active,None]
   return out,clamps
  def hostfixture(counts,who,lane,kind,generation,dtype):
   n=counts[who];g=torch.Generator(device='cpu').manual_seed(731+sum(counts)*3+generation*41+lane*7+who*1009)
   scale={'global':.25,'skew':1.,'owner0':.5,'clamp':64.,'zero':0.,'invalid':.25}[kind]
   x=(torch.randn((n,H),generator=g)*scale).to(torch.bfloat16)
   ids=torch.rand((n,G),generator=g).topk(K,-1).indices
   if kind in ('owner0','clamp','zero'):ids=torch.rand((n,E),generator=g).topk(K,-1).indices
   if kind=='skew':ids=((torch.arange(K)[None,:]+generation*7+lane+who*17)%G).expand(n,-1)
   if kind=='invalid':ids[::2]=-1
   w=torch.rand((n,K),generator=g);w/=w.sum(-1,keepdim=True)
   return x,w,ids.to(dtype)
  for caseindex,counts in enumerate(shapes):
   counts=tuple(counts);total=sum(counts);n=counts[rank];offset=sum(counts[:rank])
   sampleids=[sum(counts[:r])+j for r in range(4) for j in range(min(args.oracle_rows,counts[r]))]
   ownsel=list(range(rank*args.oracle_rows,(rank+1)*args.oracle_rows))
   for dtype in (torch.int32,torch.int64):
    owners=[];fixtures=[]
    for lane in (0,1):
     x=torch.empty((n,H),device=dev,dtype=torch.bfloat16);w=torch.empty((n,K),device=dev,dtype=torch.float32);ids=torch.empty((n,K),device=dev,dtype=dtype)
     ws=[];ex=experts[lane];pf=pfs[lane]
     for shape in ex.workspace_shapes(total,H,H,K,G,E,None,MoEActivation.SILU)[:2]:raw,v=guard(shape);owners.append(raw);ws.append(v)
     raw,out=guard((n,H));owners.append(raw);raw,partial=guard((total,H));owners.append(raw)
     fixtures.append({'x':x,'w':w,'ids':ids,'out':out,'partial':partial,'ws':ws})
    last_fields={}
    def call(lane):
     f=fixtures[lane];ex=experts[lane];pf=pfs[lane]
     with lanecontext(lane,counts):
      aq,asc,meta,newids,neww=pf.prepare(f['x'],f['w'],f['ids'],G,mapping,False,ex.quant_config,defer_input_quant=True)
      assert asc is None and meta is None and aq.dtype==torch.bfloat16 and newids is not None and neww is not None
      last_fields[lane]=(aq,neww,newids)
      ex.apply(f['partial'],aq,layer.w13_weight,layer.w2_weight,neww,newids,MoEActivation.SILU,G,mapping,asc,None,f['ws'][0],f['ws'][1],meta,False)
      pf.finalize(f['out'],f['partial'],neww,newids,False,ex.finalize_weight_and_reduce_impl())
    def runboth():
     call(0);call(1)
    def fill(kind,generation):
     for lane,f in enumerate(fixtures):
      xx,ww,ii=hostfixture(counts,rank,lane,kind,generation,dtype);f['x'].copy_(xx);f['w'].copy_(ww);f['ids'].copy_(ii)
    fill('global',0);torch.cuda.synchronize()
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
     for _ in range(3):runboth()
    stream.synchronize()
    # Same-stream BOTH-lane capture; collectives remain native and ordered.
    # No nativeDBO hostthreads, commstreamoverlap, or separate concurrent graphs claimed.
    graph=torch.cuda.CUDAGraph()
    dist.barrier(group=cpu_group)
    with torch.cuda.graph(graph,stream=stream):runboth()
    graph_fields={lane:last_fields[lane] for lane in (0,1)}
    signatures={lane:tuple(t.data_ptr() for t in graph_fields[lane]) for lane in (0,1)}
    assert len({fixtures[l]['partial'].data_ptr() for l in (0,1)})==2
    for kind in args.routes.split(','):
     for generation in (0,1):
      fill(kind,generation);torch.cuda.synchronize();before=[[t.clone() for t in (f['x'],f['w'],f['ids'])] for f in fixtures]
      with torch.cuda.stream(stream):runboth()
      stream.synchronize();eager=[{'out':f['out'].clone(),'partial':f['partial'][sampleids].cpu()} for f in fixtures]
      with torch.cuda.stream(stream):graph.replay()
      stream.synchronize()
      for lane,f in enumerate(fixtures):
       def inspect():
        assert all(torch.equal(t,b) for t,b in zip((f['x'],f['w'],f['ids']),before[lane]))
        assert all(bool((o[:2048]==7).all() and (o[-2048:]==7).all()) for o in owners)
        expected=[hostfixture(counts,who,lane,kind,generation,dtype) for who in range(4)]
        exx=torch.cat([v[0] for v in expected]);exw=torch.cat([v[1] for v in expected]);exids=torch.cat([v[2] for v in expected])
        assert tuple(t.data_ptr() for t in graph_fields[lane])==signatures[lane]
        for got,want in zip(graph_fields[lane],(exx,exw,exids)):
         assert got.dtype==want.dtype and got.shape==want.shape
         assert torch.equal(got.cpu().contiguous().view(torch.uint8),want.contiguous().view(torch.uint8)),'AG field bytes differ'
        ge=metric(f['out'],eager[lane]['out']);assert passed(ge)
        locrecipe,clamped=oracle(exx[sampleids],exids[sampleids],exw[sampleids],True)
        unquant,_=oracle(exx[sampleids],exids[sampleids],exw[sampleids],False)
        partial=f['partial'][sampleids].cpu();pcmp=metric(partial,locrecipe);ucmp=metric(partial,unquant)
        assert passed(pcmp),'Local Humming independent recipe failed '+str(pcmp)
        if kind=='clamp' and rank==0:assert clamped>0
        if kind=='owner0' and rank!=0:assert torch.count_nonzero(partial)==0
        return {'partial':partial,'recipe':locrecipe.to(torch.bfloat16),'unquant':unquant,'local_recipe_check':pcmp,'unquant_diagnostic':ucmp,'graph_eager':ge,'clamped':clamped}
       sampled=coordinated(f'{caseindex}/{str(dtype)}/{lane}/{kind}/{generation}/local',inspect)
       allsample=[None]*4;dist.all_gather_object(allsample,sampled,group=cpu_group)
       def check_rs():
        actualsum=sum(z['partial'].double() for z in allsample).to(torch.bfloat16)
        recipesum=sum(z['recipe'].double() for z in allsample).to(torch.bfloat16)
        unquantsum=sum(z['unquant'].double() for z in allsample)
        out=f['out'][:args.oracle_rows].cpu()
        rs=metric(out,actualsum[ownsel]);recipe=metric(out,recipesum[ownsel]);unquant=metric(out,unquantsum[ownsel])
        # Native BF16 NCCL SUM may round intermediate adds in a tree/ring.
        # Tight numerical RS gate, not false bitwise exact arithmetic assertion.
        assert passed(rs,rel=.02,cos=.999),'Native RS differs from CPUexpandedpartials'
        assert passed(recipe),'End-to-end independent recipe mismatch'
        return {'native_RS_CPU_sum':rs,'complete_independent_recipe':recipe,'complete_unquant_diagnostic':unquant}
       checks=coordinated(f'{caseindex}/{str(dtype)}/{lane}/{kind}/{generation}/RS',check_rs)
       row={'counts':counts,'dtype':str(dtype),'lane':lane,'route':kind,'generation':generation,'passed':True,'AG_fields_byte_exact':True,'input_immutable':True,'guards':True,'sample_global_rows':sampleids,'clamped_values':sampled['clamped'],'local_recipe':sampled['local_recipe_check'],'unquant_local_diagnostic':sampled['unquant_diagnostic'],'graph_eager':sampled['graph_eager'],**checks}
       report['records'].append(row);emit('numeric',**row)
    fill('global',3);torch.cuda.synchronize()
    times=[]
    for _ in range(args.rounds):
     dist.barrier(group=cpu_group)
     with torch.cuda.stream(stream):
      for _ in range(3):graph.replay()
      a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record()
      for _ in range(args.iterations):graph.replay()
      b.record()
     b.synchronize();localms=a.elapsed_time(b)/args.iterations
     allms=[None]*4;dist.all_gather_object(allms,localms,group=cpu_group);times.append(max(allms))
    emit('timing',counts=counts,dtype=str(dtype),two_lane_ms=times,median_two_lane_ms=statistics.median(times),scope='2nativeAG+2HummingMoE+2nativeRSsameStream',official_tps=None)
    del graph,graph_fields,fixtures,owners,eager,before;torch.cuda.synchronize();dist.barrier(group=cpu_group)
  assert all(hashlib.sha256(v.numpy().tobytes()).hexdigest()==hostsha[k] for k,v in host.items())
  flags=[None]*4;dist.all_gather_object(flags,True,group=cpu_group);assert all(flags)
  report.update(passed=True,native_DBO_threads_qualified=False,full_model_qualified=False,formal_score=None)
  emit('complete',passed=True)
 except BaseException as e:
  report.update(error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc());emit('failure',error=str(e),traceback=traceback.format_exc());raise
 finally:
  (args.output/f'rank{rank}-summary.json').write_text(json.dumps(report,indent=2));handle.close()
  if initialized:
   try:destroy_model_parallel();destroy_distributed_environment()
   except Exception:pass
  stack.close()

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpu-check',action='store_true');p.add_argument('--run-gpu',action='store_true');p.add_argument('--output',type=Path);p.add_argument('--model',type=Path,default=Path('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731'));p.add_argument('--shapes',default='80,80,80,80;40,40,40,40;64,64,64,64');p.add_argument('--routes',default='global,owner0,skew,clamp,zero,invalid');p.add_argument('--cpu-threads',type=int,default=4);p.add_argument('--oracle-rows',type=int,choices=[1,2],default=2);p.add_argument('--rounds',type=int,default=5);p.add_argument('--iterations',type=int,default=10);p.add_argument('--timeout',type=int,default=600);p.add_argument('--rel',type=float,default=.06);p.add_argument('--cos',type=float,default=.998)
 a=p.parse_args();assert set(a.routes.split(','))<=set(['global','owner0','skew','clamp','zero','invalid']);assert a.rounds>=3 and a.iterations>0
 if a.cpu_check:cpu_check(a)
 else:assert a.output is not None;run(a)
