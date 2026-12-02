#!/usr/bin/env python3
"""Unrun GraphRS gate: exact V2 prepare + native Humming E64 + new capture-only finalizer + sharedGEMM substitute. Not native sharedMLP/DBO/model/score.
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

EXTRA_PINS.update({'vllm/distributed/device_communicators/cuda_communicator.py':'b129b6a99e9382dc472c96e9497f4e3e12c346fc115af7abb12bbeda0b7f60f3','vllm/distributed/device_communicators/pynccl.py':'2e63b5e2f08e52d495323ee96b624cce0f94362c175bf3cb0f33efde01b65991','humming/config/mma.py': '426a3a55008f16dff8890650e4961d5571f37941c0b56be511507c1f47b500b6', 'humming/tune/sm120.py': '6433bbd30f730b52b40b724e86b01f8a085bdc05c79151e331908ee04b36dbc0', 'humming/forward.py': '0bacc502c43919cc573505f507af699f33db700f1029c4668fb1c26df9544b36', 'humming/ops/input.py': '004c8cbcdd46d9335e6499fd1498d8d520c9e29b441f332347ff5304c15de937', 'humming/config/config.py': '00eceae9c35e0402b33a214c24ace7f3079a519f91161332faa3e83fba1297ae', 'humming/kernel/process_input.py': 'bcc24dd9113b3ec912e7e2f52c4e03f5eda1ac3fa9654e111d53bb088ebfc912', 'humming/include/humming/kernel/process_input/quantization.cuh': '42c48fa3b7497f66a93947f6d281433eac14d5cda6dc4dd6698ba7c9bb3ed0e4', 'humming/include/humming/kernel/process_input.cuh': '244f4bf777170fa5887e6a37f4d5b36397a5c1b632aae428637e7faab5e2a85b'})

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def parse_shapes(s):
 a=[tuple(map(int,x.split(','))) for x in s.split(';')]
 assert a and all(len(v)==4 and min(v)>=0 and sum(v)>0 and max(v)<=4175 for v in a)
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
  for idsbytes in (24,48):
   stride=((H+128+24+idsbytes+15)//16)*16
   assert stride in (4272,4304) and stride%16==0
   assert 4248%8==0 and stride>=4248+idsbytes
   raw=bytearray(stride)
   fields=[bytes((i*7+3)%256 for i in range(H)),bytes((i*11+5)%256 for i in range(128)),bytes((i*13+9)%256 for i in range(24)),bytes((i*17+11)%256 for i in range(idsbytes))]
   for off,buf in zip((0,H,H+128,H+128+24),fields):raw[off:off+len(buf)]=buf
   assert all(raw[off:off+len(buf)]==buf for off,buf in zip((0,H,H+128,H+128+24),fields))
   assert raw[4248+idsbytes:]==bytes(stride-4248-idsbytes)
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
 report={'passed':False,'predecessor_sha256':'250b937736bfbc708d7eb665ed6f53549f7fbfb0ad654c2640e8f983a8b7634e','rank':rank,'physical_GPU':rank,'scope':'V2prepare_nativeE64_BF16RS_captureFinalizer_sharedGEMMsubstitute_twoIndependentLanesSequentialWholeDecodeGraphs_NOTnativeSharedMLPorDBOorModelorScore','records':[],'script_sha256':sha(__file__),'common_sha256':COMMON_SHA}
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
  init_workspace_manager(dev,num_ubatches=1,num_lanes=4)
  torch.backends.cuda.matmul.allow_tf32=False
  sys.path.insert(0,str(ROOT/'runtime/patches'))
  from c64_humming import agrs
  from c64_humming_prequant import pf as quant_pf
  from c64_humming_prequant.policy import pool_key as qpool_key
  from c64_humming_singlepacket import pf as packet_pf
  from c64_humming_singlepacket.integrity import verify as verify_v2
  from c64_humming_singlepacket.kernels import pack_fields,unpack_fields
  from c64_humming_singlepacket.policy import pool_key as packet_pool_key
  from c64_humming_graph_rs import graph_rs
  from c64_humming_graph_rs.integrity import verify as verify_graph_rs
  from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
  from vllm.model_executor.layers.quantization.utils.humming.moe import HummingMoEQuantConfig
  from vllm.v1.worker.workspace import current_workspace_manager
  from vllm.utils.torch_utils import current_stream
  from humming.forward import may_process_input
  from types import SimpleNamespace
  report['V2_pins']=verify_v2();report['graph_RS_pins']=verify_graph_rs()
  agrs.install()
  assert not agrs._B.ub.dbo_enabled(), 'No invented DBO contexts'
  D=SimpleNamespace(Base=MoEPrepareAndFinalizeNaiveDPEPModular,Experts=HummingGroupedExperts,Quant=HummingMoEQuantConfig,AgRs=AgRsAll2AllManager,torch=torch,agrs=agrs,process=may_process_input,manager=current_workspace_manager,current_stream=current_stream,parent_build=quant_pf.build_class,pack=lambda *a:pack_fields[(a[5],)](*a,8192),unpack=lambda *a:unpack_fields[(a[5],)](*a,8192))
  BaselinePF=packet_pf.build_class(D)
  AsyncPF=graph_rs.build_class(D,BaselinePF)
  assert graph_rs.RESOURCE_KEY[-1]=='v2-two-stream-pool', 'Use exact V2 stream-safe adapter'
  report['graph_stream_policy']='two preinitialized distinct handles per slot; actualCUDA+vLLMcache checked; choose != compute'
  assert AsyncPF.prepare is BaselinePF.prepare and AsyncPF.prepare_async is BaselinePF.prepare_async
  assert BaselinePF.finalize_async is agrs._finalize_async
  assert AsyncPF.finalize_async is not BaselinePF.finalize_async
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
  from humming.forward import may_process_input
  for c in layer.humming_configs.values():
   assert c.as_dtype.dtype_str=='float8e8m0' and c.input_quant_mode.value=='dynamic_group'
   assert not c.input_quant_mode.has_secondary_scale
  assert quant.w1_hadamard_block_size<=1
  arms=('sync','async');experts={}
  for arm in arms:
   for lane in (0,1):
    ex=HummingGroupedExperts(mc,quant)
    assert ex.expects_unquantized_inputs and ex.activation_config.clamp_limit==10.
    assert not ex.compute_config.get('use_m_major_input_scale',False)
    experts[(arm,lane)]=ex
  report.update(native_pins={**common.PINS,**EXTRA_PINS},weights_inventory=inventory,
   host_sha256=hostsha,backend=selected.__name__,humming_config={k:str(v) for k,v in layer.humming_configs.items()},
   full_model_quality_established=False,native_async_or_DBO_threads_qualified=False)
  envkeys=('CUDA_VISIBLE_DEVICES','CUDA_MODULE_LOADING','NCCL_PROTO','NCCL_MIN_NCHANNELS','NCCL_MAX_NCHANNELS','NCCL_P2P_DISABLE','NCCL_SHM_DISABLE','NCCL_ALGO','VLLM_USE_DEEP_GEMM_E8M0','VLLM_USE_V2_MODEL_RUNNER','TRITON_INTERPRET')
  report['math_env']={k:os.environ[k] for k in envkeys if k in os.environ}
  emit('constructed',start_expert=start,E=E,topk=K,clamp=10,backend=selected.__name__,
       arms=['V2captureSyncBF16RS_then_sharedGEMM','V2captureAsyncBF16RS_overlap_sharedGEMM'])
  @contextlib.contextmanager
  def lanecontext(arm,lane,counts):
   slot=lane if arm=='sync' else 2+lane
   meta=DPMetadata(torch.tensor(counts,dtype=torch.int32,device='cpu'))
   ctx=ForwardContext(no_compile_layers={},attn_metadata={},slot_mapping={},dp_metadata=meta)
   with use_workspace_lane(slot),meta.sp_local_sizes(sequence_parallel_size=1),override_forward_context(ctx):yield
  def guard(shape,dtype=torch.bfloat16):
   n=1
   for v in shape:n*=v
   raw=torch.full((n+4096,),7,dtype=dtype,device=dev);return raw,raw[2048:-2048].view(shape)
  def disjoint(views):
   spans=[(t.data_ptr(),t.data_ptr()+t.numel()*t.element_size()) for t in views]
   return all(a1<=b0 or b1<=a0 for i,(a0,a1) in enumerate(spans) for b0,b1 in spans[i+1:])
  def metric(a,b):
   x=a.float().flatten();y=b.float().flatten();zero=bool(torch.count_nonzero(y)==0);norm=y.norm()
   if x.numel()==0:return {'relative_l2':0.,'cosine':1.,'max_abs':0.,'finite':True,'reference_zero':True,'actual_exact_zero':True,'empty_rank_no_output_numeric_claim':True}
   return {'relative_l2':float((x-y).norm()/norm.clamp_min(1e-20)),
    'cosine':float(torch.dot(x,y)/(x.norm()*norm).clamp_min(1e-20)) if not zero else float(torch.equal(x,y)),
    'max_abs':float((x-y).abs().max()),'finite':bool(torch.isfinite(x).all()),
    'reference_zero':zero,'actual_exact_zero':bool(torch.count_nonzero(x)==0)}
  def passed(m,rel=args.rel,cos=args.cos):return m['finite'] and (m['actual_exact_zero'] if m['reference_zero'] else m['relative_l2']<=rel and m['cosine']>=cos)
  lut=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],dtype=torch.float32)
  def expand(p,s):
   nib=torch.stack([p&15,p>>4],-1).reshape(p.shape[0],p.shape[1]*2).long()
   return lut[nib]*torch.exp2(s.float()-127).repeat_interleave(32,1)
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
  def independent_qfields(x):
   assert x.device.type=='cpu'
   b=x.float().reshape(len(x),H//32,32);raw=(b.abs().amax(-1)/448.).clamp_min(1e-30)
   mant,exp=torch.frexp(raw);power=exp-(mant==.5).to(exp.dtype);sf=(power+127).to(torch.int32)
   scale=torch.ldexp(torch.ones_like(raw),power)
   q=common.cpu_e4m3_rn(torch,b/scale[:,:,None]).reshape(len(x),H)
   qb=q.to(torch.float8_e4m3fn).view(torch.uint8)
   s=sf.view(len(x),H//128,4)
   return qb,s[:,:,0]|(s[:,:,1]<<8)|(s[:,:,2]<<16)|(s[:,:,3]<<24)
  def independent_packet(qb,ss,ww,ii):
   assert all(z.device.type=='cpu' and z.is_contiguous() for z in (qb,ss,ww,ii))
   stride=((4248+ii.element_size()*K+15)//16)*16
   out=torch.zeros((len(qb),stride),dtype=torch.uint8)
   for offset,v in [(0,qb),(H,ss.view(torch.uint8)),(4224,ww.view(torch.uint8)),(4248,ii.view(torch.uint8))]:out[:,offset:offset+v.shape[1]].copy_(v)
   return out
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
  # SharedGEMM substitute: actual shared_experts FP8 source weights expanded
  # and rounded to BF16. This is deliberately NOT native FP8 activation/DG math.
  shared_host={};shared_inventory=[]
  for mat in ('w1','w3','w2'):
   fields={}
   for field in ('weight','scale'):
    key=f'layers.0.ffn.shared_experts.{mat}.{field}';raw,sp=common.raw_tensor(args.model,index,key)
    assert sp['dtype']==('F8_E4M3' if field=='weight' else 'F8_E8M0')
    fields[field]=torch.frombuffer(bytearray(raw),dtype=torch.uint8).reshape(sp['shape']).clone()
    shared_inventory.append({'key':key,'shape':sp['shape'],'dtype':sp['dtype'],'sha256':hashlib.sha256(raw).hexdigest()})
   values=fields['weight'].view(torch.float8_e4m3fn).float()
   scales=torch.exp2(fields['scale'].float()-127).repeat_interleave(128,0).repeat_interleave(128,1)
   shared_host[mat]=(values*scales).to(torch.bfloat16).contiguous()
  assert shared_host['w1'].shape==shared_host['w3'].shape==(I,H) and shared_host['w2'].shape==(H,I)
  shared_host['up']=torch.cat([shared_host['w1'],shared_host['w3']],0)
  shared_gpu={k:v.to(dev) for k,v in shared_host.items() if k in ('up','w2')}
  report.update(shared_weight_inventory=shared_inventory,shared_scope='actualSharedFP8weights_expandedBF16_GEMMsubstitute_NOTnativeFP8sharedMLP',native_shared_MLP_qualified=False,native_DBO_threads_qualified=False)
  def shared_gpu_call(x):
   z=torch.nn.functional.linear(x,shared_gpu['up'])
   a,b=z.chunk(2,-1);inter=(torch.nn.functional.silu(a.clamp(max=10))*b.clamp(-10,10)).to(torch.bfloat16)
   return torch.nn.functional.linear(inter,shared_gpu['w2'])
  def shared_cpu_oracle(x):
   z=(x.float()@shared_host['up'].float().T).to(torch.bfloat16).float()
   a,b=z.chunk(2,-1);gate=torch.nn.functional.silu(a.clamp(max=10).to(torch.bfloat16)).float();inter=(gate*b.clamp(-10,10)).to(torch.bfloat16).float()
   return (inter@shared_host['w2'].float().T).to(torch.bfloat16)
  for caseindex,counts in enumerate(shapes):
   counts=tuple(counts);total=sum(counts);n=counts[rank]
   sampleids=[sum(counts[:r])+j for r in range(4) for j in range(min(args.oracle_rows,counts[r]))]
   samplecounts=[min(args.oracle_rows,x) for x in counts]
   ownsel=list(range(sum(samplecounts[:rank]),sum(samplecounts[:rank+1])))
   for dtype in (torch.int32,torch.int64):
    owners=[];fixtures={};last_fields={};streams={arm:torch.cuda.Stream() for arm in arms}
    for arm in arms:
     for lane in (0,1):
      ex=experts[(arm,lane)];views=[]
      # Distinct arm/laneinputs make crossgraphoverwrite visible. Samevaluesfill.
      x=torch.empty((n,H),device=dev,dtype=torch.bfloat16);w=torch.empty((n,K),device=dev,dtype=torch.float32);ids=torch.empty((n,K),device=dev,dtype=dtype)
      ws=[]
      for shape in ex.workspace_shapes(total,H,H,K,G,E,None,MoEActivation.SILU)[:2]:
       raw,v=guard(shape);owners.append(raw);ws.append(v);views.append(v)
      raw,out=guard((n,H));owners.append(raw);views.append(out)
      partial=None;qbytes=None;scales=None;packet=None;unpacked=None
      pf=(BaselinePF if arm=='sync' else AsyncPF)(num_dispatchers=4)
      pf.post_init_setup(ex)
      raw,shared=guard((n,H));owners.append(raw);views.append(shared)
      raw,combined=guard((n,H));owners.append(raw);views.append(combined)
      assert disjoint(views),'PFinput/workspace/output overlap'
      fixtures[(arm,lane)]={'x':x,'w':w,'ids':ids,'ws':ws,'out':out,'partial':partial,'pf':pf,'qbytes':qbytes,'scales':scales,'views':views,'packet':packet,'unpacked':unpacked,'shared':shared,'combined':combined}
    assert disjoint([v for f in fixtures.values() for v in f['views']]),'arm/lane workspace aliases'
    emit('shape_resources',counts=counts,dtype=str(dtype),resources={str(k):{'input_ptrs':[f[z].data_ptr() for z in ('x','w','ids')],'owner_spans':[(v.data_ptr(),v.numel()*v.element_size()) for v in f['views']],'q_ptr':None,'scale_ptr':None} for k,f in fixtures.items()})
    def call(arm,lane):
     f=fixtures[(arm,lane)];ex=experts[(arm,lane)]
     with lanecontext(arm,lane,counts):
      # This is the real V2 prepare class, shape policy, native counts and kernels.
      hook,receiver=f['pf'].prepare_async(f['x'],f['w'],f['ids'],G,mapping,False,ex.quant_config,defer_input_quant=True)
      if hook is not None:hook()
      aq,asc,meta,newids,neww=receiver()
      domain='graph' if torch.cuda.is_current_stream_capturing() else 'eager'
      qowner=current_workspace_manager().get_persistent_resource(qpool_key(domain),lambda:None)
      f['qbytes']=qowner.qbytes[:n];f['scales']=qowner.scales[:n]
      owner=current_workspace_manager().get_persistent_resource(packet_pool_key(domain),lambda:None)
      selected=f['pf']._sp_observed['selected_path']
      f['packet']=owner.local[:n*((4248+f['ids'].element_size()*6+15)//16*16)].view(n,-1) if selected=='packet' and n else None
      f['selected_path']=selected
      f['partial']=f['pf'].allocate_fused_expert_output((total,H),torch.bfloat16,dev,ex.finalize_weight_and_reduce_impl())
      assert f['partial'] is not None and f['partial'].shape==(total,H)
      assert meta is None and newids is not None and neww is not None
      assert asc.dtype==torch.int32 and aq.dtype==torch.float8_e4m3fn
      last_fields[(arm,lane)]=(aq,neww,newids,asc)
      ex.apply(f['partial'],aq,layer.w13_weight,layer.w2_weight,neww,newids,MoEActivation.SILU,G,mapping,asc,None,f['ws'][0],f['ws'][1],meta,False)
      hook,receiver=f['pf'].finalize_async(f['out'],f['partial'],neww,newids,False,ex.finalize_weight_and_reduce_impl())
      # Match native MK order: shared compute happens before this own receiver.
      f['shared'].copy_(shared_gpu_call(f['x']))
      if hook is not None:hook()
      receiver()
      torch.add(f['out'],f['shared'],out=f['combined'])
    def runboth(arm):call(arm,0);call(arm,1)
    def poison(arm,graph_fields=None):
     for lane in (0,1):
      f=fixtures[(arm,lane)]
      for key in ('out','shared','combined'):
       f[key].fill_(float('nan'))
      slot=lane if arm=='sync' else 2+lane
      resources=current_workspace_manager()._persistent_resources[slot]
      for domain in ('eager','graph'):
       ck=('task3_agrs_nightly_combine',domain,H,torch.bfloat16,34304)
       if ck in resources:resources[ck].tensor[:total].fill_(float('nan'))
       qowner=resources[qpool_key(domain)];qowner.qbytes[:n].fill_(165);qowner.scales[:n].fill_(-2147483648)
       packetowner=resources[packet_pool_key(domain)]
       stride=((4248+f['ids'].element_size()*K+15)//16)*16
       packetowner.local[:n*stride].fill_(165)
       for tensor in (packetowner.q[:total],packetowner.scale[:total],packetowner.weight[:total],packetowner.ids[:total*K*f['ids'].element_size()]):tensor.fill_(165)
      if graph_fields is not None:
       for t in graph_fields[(arm,lane)]:
        if t is not None:t.view(torch.uint8).fill_(165)
     torch.cuda.synchronize()
    def fill(kind,generation):
     for (arm,lane),f in fixtures.items():
      xx,ww,ii=hostfixture(counts,rank,lane,kind,generation,dtype)
      f['x'].copy_(xx);f['w'].copy_(ww);f['ids'].copy_(ii)
    fill('global',0);torch.cuda.synchronize();graphs={};graphfields={};signatures={}
    for arm in arms:
     with torch.cuda.stream(streams[arm]):
      for _ in range(3):runboth(arm)
     streams[arm].synchronize();dist.barrier(group=cpu_group)
     graph=torch.cuda.CUDAGraph()
     with torch.cuda.graph(graph,stream=streams[arm]):runboth(arm)
     graphs[arm]=graph
     for lane in (0,1):
      fields=last_fields[(arm,lane)];graphfields[(arm,lane)]=fields
      
      signatures[(arm,lane)]=tuple(t.data_ptr() if t is not None else None for t in fields)
      f=fixtures[(arm,lane)]
      f['graph_state']={key:f[key] for key in ('partial','qbytes','scales','packet','selected_path')}
      if arm=='async':
       assert f['pf']._grs_observed['mode']=='whole'
       assert f['pf']._grs_stats['capture_whole']>0
       assert not any(k.startswith('parent_capture') for k in f['pf']._grs_stats)
      with lanecontext(arm,lane,counts):
       owner=current_workspace_manager().get_persistent_resource(('task3_agrs_nightly_combine','graph',H,torch.bfloat16,34304),lambda:None)
       assert owner.last_done is None
       assert f['partial'].untyped_storage().data_ptr()==owner.tensor.untyped_storage().data_ptr()
    for kind in args.routes.split(','):
     for generation in (0,1):
      fill(kind,generation);torch.cuda.synchronize()
      before={k:[t.clone() for t in (f['x'],f['w'],f['ids'])] for k,f in fixtures.items()}
      expected={};recipes={};unquants={};clampcounts={}
      for lane in (0,1):
       hs=[hostfixture(counts,who,lane,kind,generation,dtype) for who in range(4)]
       xx=torch.cat([z[0] for z in hs]);ww=torch.cat([z[1] for z in hs]);ii=torch.cat([z[2] for z in hs])
       qb,ss=independent_qfields(xx);expected[lane]=(xx,ww,ii,qb,ss)
       recipes[lane],clampcounts[lane]=oracle(xx[sampleids],ii[sampleids],ww[sampleids],True)
       unquants[lane],_=oracle(xx[sampleids],ii[sampleids],ww[sampleids],False)
      eager={};fieldchecks={}
      for arm in arms:
       poison(arm)
       with torch.cuda.stream(streams[arm]):runboth(arm)
       streams[arm].synchronize()
       for lane in (0,1):
        f=fixtures[(arm,lane)];eager[(arm,lane)]={'out':f['out'].clone(),'shared':f['shared'].clone(),'combined':f['combined'].clone(),'all_partial':f['partial'].clone(),'partial':f['partial'][sampleids].cpu()}
        if arm in arms:
         localq,localscale=independent_qfields(hostfixture(counts,rank,lane,kind,generation,dtype)[0])
         fieldchecks[(arm,lane)]={'local_eager_qbytes_exact':torch.equal(f['qbytes'].cpu(),localq),'local_eager_scalewords_exact':torch.equal(f['scales'].cpu(),localscale)}
      # Eager PF updates fixture owner references; restore the actual captured
      # graph buffers before replay and inspection. Never qualify stale eager data.
      for f in fixtures.values():f.update(f['graph_state'])
      # Each arm's entire2lanegraph runs to completion before the otherarm.
      # This is notnativeDBO concurrencyqualification.
      for arm in arms:
       poison(arm,graphfields)
       with torch.cuda.stream(streams[arm]):graphs[arm].replay()
       streams[arm].synchronize()
      for lane in (0,1):
       control=metric(fixtures[('async',lane)]['combined'],fixtures[('sync',lane)]['combined'])
       coordinated(f'{caseindex}/{str(dtype)}/{lane}/{kind}/{generation}/control',lambda: None if passed(control,.03,.999) else (_ for _ in ()).throw(AssertionError(control)))
       for arm in arms:
        f=fixtures[(arm,lane)]
        def inspect():
         assert all(torch.equal(t,b) for t,b in zip((f['x'],f['w'],f['ids']),before[(arm,lane)]))
         assert all(bool((o[:2048]==7).all() and (o[-2048:]==7).all()) for o in owners)
         assert disjoint([v for z in fixtures.values() for v in z['views']])
         fields=graphfields[(arm,lane)];assert tuple(t.data_ptr() if t is not None else None for t in fields)==signatures[(arm,lane)]
         xx,ww,ii,qb,ss=expected[lane];aq,gw,gi,gs=fields
         wants=(qb,ww,ii,ss)
         gots=(aq.view(torch.uint8),gw,gi,gs)
         for got,want in zip(gots,wants):
          assert got.dtype==want.dtype and got.shape==want.shape
          assert torch.equal(got.cpu().contiguous().view(torch.uint8),want.contiguous().view(torch.uint8)),'AGbytes mismatch'
         if arm in arms:
          assert all(fieldchecks[(arm,lane)].values())
          localq,localscale=independent_qfields(hostfixture(counts,rank,lane,kind,generation,dtype)[0])
          assert torch.equal(f['qbytes'].cpu(),localq) and torch.equal(f['scales'].cpu(),localscale),'q/scales overwritten in expertapply'
         if f['selected_path']=='packet':
          epacket=independent_packet(qb,ss,ww,ii);lo=sum(counts[:rank])
          assert torch.equal(f['packet'].cpu(),epacket[lo:lo+n]),'Local graph packet bytes mismatch'
         nolocal=~((ii>=start)&(ii<start+E)).any(-1);nolocal_gpu=nolocal.to(dev)
         # Full outputs, not just selected active rows: never miss invalid rows.
         assert bool(torch.isfinite(f['partial']).all() and torch.isfinite(f['out']).all())
         assert bool(torch.isfinite(eager[(arm,lane)]['all_partial']).all() and torch.isfinite(eager[(arm,lane)]['out']).all())
         assert torch.count_nonzero(f['partial'][nolocal_gpu])==0 and torch.count_nonzero(eager[(arm,lane)]['all_partial'][nolocal_gpu])==0
         local_invalid=(~(ii>=0).any(-1))[sum(counts[:rank]):sum(counts[:rank])+n].to(dev)
         assert torch.count_nonzero(f['out'][local_invalid])==0 and torch.count_nonzero(eager[(arm,lane)]['out'][local_invalid])==0
         if kind=='zero':
          assert all(torch.count_nonzero(z)==0 for z in (f['partial'],f['out'],eager[(arm,lane)]['all_partial'],eager[(arm,lane)]['out']))
         ge=metric(f['combined'],eager[(arm,lane)]['combined']);assert passed(ge)
         sharedref=shared_cpu_oracle(hostfixture(counts,rank,lane,kind,generation,dtype)[0][:args.oracle_rows])
         sharedcheck=metric(f['shared'][:args.oracle_rows].cpu(),sharedref);assert passed(sharedcheck,.02,.999)
         assert bool(torch.isfinite(f['shared']).all() and torch.isfinite(f['combined']).all())
         partial=f['partial'][sampleids].cpu();pcmp=metric(partial,recipes[lane]);ucmp=metric(partial,unquants[lane])
         assert passed(pcmp),'LocalHummingrecipe mismatch '+str(pcmp)
         if kind=='clamp' and rank==0:assert clampcounts[lane]>0
         if kind=='owner0' and rank!=0:assert torch.count_nonzero(partial)==0
         return {'partial':partial,'recipe':recipes[lane].to(torch.bfloat16),'unquant':unquants[lane],'local_recipe':pcmp,'unquant_diagnostic':ucmp,'graph_eager':ge,'shared_substitute_independent':sharedcheck}
        sampled=coordinated(f'{caseindex}/{str(dtype)}/{arm}/{lane}/{kind}/{generation}/local',inspect)
        allsample=[None]*4;dist.all_gather_object(allsample,sampled,group=cpu_group)
        def check_rs():
         actualsum=sum(z['partial'].double() for z in allsample).to(torch.bfloat16)
         recipesum=sum(z['recipe'].double() for z in allsample).to(torch.bfloat16)
         unquantsum=sum(z['unquant'].double() for z in allsample)
         out=f['out'][:min(args.oracle_rows,n)].cpu()
         rs=metric(out,actualsum[ownsel]);recipe=metric(out,recipesum[ownsel]);unquant=metric(out,unquantsum[ownsel])
         assert passed(rs,.02,.999),'NativeRS mismatch '+str(rs)
         assert passed(recipe),'Completeindependentrecipe mismatch '+str(recipe)
         sharedref=shared_cpu_oracle(hostfixture(counts,rank,lane,kind,generation,dtype)[0][:args.oracle_rows])
         combinedref=(recipesum[ownsel].float()+sharedref.float()).to(torch.bfloat16)
         combined=metric(f['combined'][:min(args.oracle_rows,n)].cpu(),combinedref)
         assert passed(combined),'Complete routed+shared substitute recipe mismatch '+str(combined)
         return {'native_RS_CPU_sum':rs,'complete_independent_recipe':recipe,'complete_unquant_diagnostic':unquant,'complete_routed_plus_shared_substitute':combined}
        checks=coordinated(f'{caseindex}/{str(dtype)}/{arm}/{lane}/{kind}/{generation}/RS',check_rs)
        row={'counts':counts,'dtype':str(dtype),'arm':arm,'lane':lane,'route':kind,'generation':generation,'passed':True,
             'AG_fields_byte_exact':True,'packet_byte_exact':f['selected_path']=='packet','all_output_finite':True,'poisoned_before_eager_and_graph':True,'all_no_local_partial_zero':True,'input_immutable':True,'guards':True,'owners_disjoint':True,
             'sample_global_rows':sampleids,'clamped_values':clampcounts[lane],
             'local_recipe':sampled['local_recipe'],'unquant_local_diagnostic':sampled['unquant_diagnostic'],
             'graph_eager':sampled['graph_eager'],'sync_vs_async_combined':control,'shared_substitute_independent':sampled['shared_substitute_independent'],
             'local_prequant_fields':fieldchecks.get((arm,lane)),**checks}
        report['records'].append(row);emit('numeric',**row)
    # Re-capture with the same slot owners on different capture streams, then
    # graph -> eager -> new graph. This checks resource/capture event domains.
    fill('skew',9);torch.cuda.synchronize();changedgraphs={}
    old_counts={key:dict(f['pf']._grs_stats) for key,f in fixtures.items() if key[0]=='async'}
    for arm in arms:
     newstream=torch.cuda.Stream()
     with torch.cuda.stream(newstream):
      runboth(arm)
     newstream.synchronize();dist.barrier(group=cpu_group)
     graph=torch.cuda.CUDAGraph()
     with torch.cuda.graph(graph,stream=newstream):runboth(arm)
     changedgraphs[arm]=(graph,newstream)
    fill('owner0',10);torch.cuda.synchronize()
    changedout={}
    for arm in arms:
     graph,newstream=changedgraphs[arm]
     with torch.cuda.stream(newstream):graph.replay()
     newstream.synchronize()
     for lane in (0,1):changedout[(arm,lane)]=fixtures[(arm,lane)]['combined'].clone()
    for lane in (0,1):
     value=metric(changedout[('async',lane)],changedout[('sync',lane)])
     coordinated('changed_capture/'+str(lane),lambda:None if passed(value,.03,.999) else (_ for _ in ()).throw(AssertionError(value)))
     assert fixtures[('async',lane)]['pf']._grs_stats['capture_whole']>old_counts[('async',lane)].get('capture_whole',0)
    emit('changed_capture',counts=counts,dtype=str(dtype),different_capture_stream=True,eager_between_captures=True,passed=True,native_DBO_qualified=False)
    for f in fixtures.values():f.update(f['graph_state'])
    # Exercise shared slot reuse across successive layers with a nonlinear
    # residual update; CPU bookkeeping does not treat 43 layers as new buffers.
    fill('global',11);torch.cuda.synchronize();reused={}
    for arm in arms:
     with torch.cuda.stream(streams[arm]):
      for _ in range(args.reuse_layers):
       graphs[arm].replay()
       for lane in (0,1):
        f=fixtures[(arm,lane)];torch.tanh(f['combined'],out=f['x'])
     streams[arm].synchronize()
     for lane in (0,1):reused[(arm,lane)]=fixtures[(arm,lane)]['combined'].clone()
    for lane in (0,1):
     value=metric(reused[('async',lane)],reused[('sync',lane)])
     coordinated('multi_layer_reuse/'+str(lane),lambda:None if passed(value,.06,.998) else (_ for _ in ()).throw(AssertionError(value)))
    emit('multi_layer_reuse',counts=counts,dtype=str(dtype),layers=args.reuse_layers,changed_input_each_layer=True,passed=True,full_model_qualified=False)
    del changedgraphs,changedout,reused
    fill('global',3);torch.cuda.synchronize();timings={arm:[] for arm in arms};timingorder=[]
    # PairedABBA fullcollective+compute makespan; maxrankperiteration.
    for _ in range(args.rounds):
     for arm in ('sync','async','async','sync'):
      dist.barrier(group=cpu_group)
      with torch.cuda.stream(streams[arm]):
       for _ in range(3):graphs[arm].replay()
       a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record()
       for _ in range(args.iterations):graphs[arm].replay()
       b.record()
      b.synchronize();localms=a.elapsed_time(b)/args.iterations
      allms=[None]*4;dist.all_gather_object(allms,localms,group=cpu_group)
      value=max(allms);timings[arm].append(value);timingorder.append({'arm':arm,'rank_ms':allms,'max_ms':value})
    med={arm:statistics.median(v) for arm,v in timings.items()}
    emit('timing',counts=counts,dtype=str(dtype),two_lane_fullchain_ms=timings,median_ms=med,
         ABBA_order=timingorder,graph_RS_fullchain_speedup=med['sync']/med['async'],
         scope='twoIndependentLaneSequentialWholeDecodeGraphs_V2Prepare_nativeHumming_BF16RS_sharedGEMMsubstitute_ownJoin_NOTnativeSharedMLP_orDBO',official_tps=None)
    emit('actual_finalizer',counts=counts,dtype=str(dtype),instances={str(k):{'class':type(f['pf']).__name__,'packet':f['pf']._sp_observed,'graph_RS':getattr(f['pf'],'_grs_observed',None),'graph_RS_calls':dict(getattr(f['pf'],'_grs_stats',{}))} for k,f in fixtures.items()},native_DBO_threads_qualified=False,native_shared_MLP_qualified=False,formal_score=None)
    del graphs,graphfields,fixtures,owners,eager,before;torch.cuda.synchronize();dist.barrier(group=cpu_group)
  assert all(hashlib.sha256(v.numpy().tobytes()).hexdigest()==hostsha[k] for k,v in host.items())
  flags=[None]*4;dist.all_gather_object(flags,True,group=cpu_group);assert all(flags)
  report.update(passed=True,graph_RS_scope='actualNewFinalizer_captureOnly_nativeBF16RS_sharedGEMMsubstitute',native_DBO_threads_qualified=False,full_model_qualified=False,formal_score=None)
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
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpu-check',action='store_true');p.add_argument('--run-gpu',action='store_true');p.add_argument('--output',type=Path);p.add_argument('--model',type=Path,default=Path('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731'));p.add_argument('--shapes',default='80,80,80,80;0,40,80,120;1,40,80,120;4175,80,80,80');p.add_argument('--routes',default='global,owner0,skew,clamp,zero,invalid');p.add_argument('--cpu-threads',type=int,default=4);p.add_argument('--oracle-rows',type=int,choices=[1,2],default=2);p.add_argument('--rounds',type=int,default=3);p.add_argument('--iterations',type=int,default=10);p.add_argument('--timeout',type=int,default=600);p.add_argument('--rel',type=float,default=.06);p.add_argument('--cos',type=float,default=.998)
 p.add_argument('--reuse-layers',type=int,default=3)
 a=p.parse_args();assert 2<=a.reuse_layers<=43 and a.rel<=.06 and a.cos>=.998
 assert set(a.routes.split(','))<=set(['global','owner0','skew','clamp','zero','invalid']);assert a.rounds>=3 and a.iterations>0
 assert all(sum(v)>0 for v in parse_shapes(a.shapes))
 if a.cpu_check:cpu_check(a)
 else:assert a.output is not None;run(a)
