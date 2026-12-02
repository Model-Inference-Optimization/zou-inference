#!/usr/bin/env python3
"""Unrun gate002: four-rank prequant four-field AG vs one-packet AG native Humming gate; poison every output.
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
 report={'passed':False,'predecessor_sha256':'cb99cd227ea3db03a1b73e19a471d82023f3061ff0f246c99bfc24c127835dcf','rank':rank,'physical_GPU':rank,'scope':'nativeDP4EP4prequant_multiAG_vs_packetAG_twoLaneSameStreamFullMoEChain,notDBOthreads/model/score','records':[],'script_sha256':sha(__file__),'common_sha256':COMMON_SHA}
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
  arms=('multi','packet');experts={}
  for arm in arms:
   for lane in (0,1):
    ex=HummingGroupedExperts(mc,quant)
    assert ex.expects_unquantized_inputs and ex.activation_config.clamp_limit==10.
    assert not ex.compute_config.get('use_m_major_input_scale',False)
    experts[(arm,lane)]=ex
  import triton
  import triton.language as tl
  @triton.jit
  def pack_fields(q,s,w,ids,p,N:tl.constexpr,STRIDE:tl.constexpr,IDBYTES:tl.constexpr,B:tl.constexpr):
   row=tl.program_id(0);j=tl.arange(0,B)
   v=tl.full((B,),0,tl.uint8)
   qv=tl.load(q+row*4096+j,mask=j<4096,other=0)
   sv=tl.load(s+row*128+j-4096,mask=(j>=4096)&(j<4224),other=0)
   wv=tl.load(w+row*24+j-4224,mask=(j>=4224)&(j<4248),other=0)
   iv=tl.load(ids+row*IDBYTES+j-4248,mask=(j>=4248)&(j<4248+IDBYTES),other=0)
   v=tl.where(j<4096,qv,v);v=tl.where((j>=4096)&(j<4224),sv,v)
   v=tl.where((j>=4224)&(j<4248),wv,v);v=tl.where((j>=4248)&(j<4248+IDBYTES),iv,v)
   tl.store(p+row*STRIDE+j,v,mask=j<STRIDE)
  @triton.jit
  def unpack_fields(p,q,s,w,ids,N:tl.constexpr,STRIDE:tl.constexpr,IDBYTES:tl.constexpr,B:tl.constexpr):
   row=tl.program_id(0);j=tl.arange(0,B);v=tl.load(p+row*STRIDE+j,mask=j<STRIDE,other=0)
   tl.store(q+row*4096+j,v,mask=j<4096)
   tl.store(s+row*128+j-4096,v,mask=(j>=4096)&(j<4224))
   tl.store(w+row*24+j-4224,v,mask=(j>=4224)&(j<4248))
   tl.store(ids+row*IDBYTES+j-4248,v,mask=(j>=4248)&(j<4248+IDBYTES))
  class PrequantPF(MoEPrepareAndFinalizeNaiveDPEPModular):
   """Standalone native prequant4AG control; no global class monkeypatch."""
   def __init__(self,qowner,sowner):
    super().__init__(num_dispatchers=4);self.qowner=qowner;self.sowner=sowner
   def quantize(self,a1,tw,ids,n,emap,weighted,q,defer):
    assert not weighted and defer and q is quant and n==G and emap is mapping
    cfg=q.w1_humming_config
    assert cfg.input_scale_group_size==32 and cfg.as_dtype.dtype_str=='float8e8m0'
    assert q.w1_hadamard_block_size<=1 and not cfg.input_quant_mode.has_secondary_scale
    assert a1.dtype==torch.bfloat16 and a1.shape==self.qowner.shape
    aq,sc,second=may_process_input(cfg,inputs=a1,outputs=self.qowner,group_scales=self.sowner,layout='normal',m_major_scale=False)
    assert second is None and aq.data_ptr()==self.qowner.data_ptr() and sc.data_ptr()==self.sowner.data_ptr()
    assert aq.dtype==torch.float8_e4m3fn and sc.dtype==torch.int32 and sc.shape==(a1.shape[0],H//128)
    assert tw.is_contiguous() and ids.is_contiguous() and tw.dtype==torch.float32 and ids.dtype in (torch.int32,torch.int64)
    return aq,sc
   def prepare(self,a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant=False):
    q,s=self.quantize(a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant)
    with self._comm_region():
     gq,gw,gi,extras=get_ep_group().dispatch(q.view(torch.uint8),topk_weights,topk_ids,is_sequence_parallel=self.is_sequence_parallel,extra_tensors=[s])
    assert gq.dtype==torch.uint8 and len(extras)==1 and extras[0].dtype==torch.int32
    return gq.view(torch.float8_e4m3fn),extras[0],None,gi,gw
  class PacketPF(PrequantPF):
   """One native AGV call with native DP counts, pack+unpack included."""
   def __init__(self,qowner,sowner,packet,unpacked,counts):
    super().__init__(qowner,sowner);self.packet=packet;self.unpacked=unpacked;self.expected_counts=counts;self.gathered=None
   def prepare(self,a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant=False):
    q,s=self.quantize(a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant)
    rows=int(a1.shape[0]);idbytes=topk_ids.element_size()*K;stride=self.packet.shape[1]
    assert stride==((4248+idbytes+15)//16)*16 and self.packet.shape[0]==rows
    pack_fields[(rows,)](q.view(torch.uint8),s.view(torch.uint8),topk_weights.view(torch.uint8),topk_ids.view(torch.uint8),self.packet,rows,stride,idbytes,8192)
    mgr=get_ep_group().device_communicator.all2all_manager
    assert type(mgr).__name__=='AgRsAll2AllManager'
    comm=mgr._get_comm_group(self.is_sequence_parallel)
    sizes=mgr._get_sizes(rows,comm)
    assert tuple(sizes)==tuple(self.expected_counts) and sizes[comm.rank_in_group]==rows
    with self._comm_region():self.gathered=comm.all_gatherv(self.packet,dim=0,sizes=sizes)
    total=sum(sizes);gq,gs,gw,gi=self.unpacked
    assert all(t.is_contiguous() for t in (self.packet,self.gathered,gq,gs,gw,gi))
    assert self.gathered.dtype==torch.uint8 and self.gathered.shape==(total,stride)
    unpack_fields[(total,)](self.gathered,gq,gs.view(torch.uint8),gw.view(torch.uint8),gi.view(torch.uint8),total,stride,idbytes,8192)
    return gq.view(torch.float8_e4m3fn),gs,None,gi,gw
  report.update(native_pins={**common.PINS,**EXTRA_PINS},weights_inventory=inventory,
   host_sha256=hostsha,backend=selected.__name__,humming_config={k:str(v) for k,v in layer.humming_configs.items()},
   full_model_quality_established=False,native_async_or_DBO_threads_qualified=False)
  envkeys=('CUDA_VISIBLE_DEVICES','CUDA_MODULE_LOADING','NCCL_PROTO','NCCL_MIN_NCHANNELS','NCCL_MAX_NCHANNELS','NCCL_P2P_DISABLE','NCCL_SHM_DISABLE','NCCL_ALGO','VLLM_USE_DEEP_GEMM_E8M0','VLLM_USE_V2_MODEL_RUNNER','TRITON_INTERPRET')
  report['math_env']={k:os.environ[k] for k in envkeys if k in os.environ}
  emit('constructed',start_expert=start,E=E,topk=K,clamp=10,backend=selected.__name__,
       arms=['prequantNative4fieldAG','prequantOnePacketNativeAGV'])
  @contextlib.contextmanager
  def lanecontext(arm,lane,counts):
   slot=lane if arm=='multi' else 2+lane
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
  for caseindex,counts in enumerate(shapes):
   counts=tuple(counts);total=sum(counts);n=counts[rank]
   sampleids=[sum(counts[:r])+j for r in range(4) for j in range(args.oracle_rows)]
   ownsel=list(range(rank*args.oracle_rows,(rank+1)*args.oracle_rows))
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
      raw,partial=guard((total,H));owners.append(raw);views.append(partial)
      raw,qbytes=guard((n,H),torch.uint8);owners.append(raw);views.append(qbytes)
      raw,scales=guard((n,H//128),torch.int32);owners.append(raw);views.append(scales)
      packet=None;unpacked=None
      if arm=='packet':
       idbytes=dtype.itemsize*K;stride=((4248+idbytes+15)//16)*16
       raw,packet=guard((n,stride),torch.uint8);owners.append(raw);views.append(packet)
       unpacked=[]
       for shape,dt in [((total,H),torch.uint8),((total,H//128),torch.int32),((total,K),torch.float32),((total,K),dtype)]:
        raw,v=guard(shape,dt);owners.append(raw);views.append(v);unpacked.append(v)
       pf=PacketPF(qbytes.view(torch.float8_e4m3fn),scales,packet,unpacked,counts)
      else:pf=PrequantPF(qbytes.view(torch.float8_e4m3fn),scales)
      assert disjoint(views),'PFinput/workspace/output overlap'
      fixtures[(arm,lane)]={'x':x,'w':w,'ids':ids,'ws':ws,'out':out,'partial':partial,'pf':pf,'qbytes':qbytes,'scales':scales,'views':views,'packet':packet,'unpacked':unpacked}
    assert disjoint([v for f in fixtures.values() for v in f['views']]),'arm/lane workspace aliases'
    emit('shape_resources',counts=counts,dtype=str(dtype),resources={str(k):{'input_ptrs':[f[z].data_ptr() for z in ('x','w','ids')],'owner_spans':[(v.data_ptr(),v.numel()*v.element_size()) for v in f['views']],'q_ptr':None if f['qbytes'] is None else f['qbytes'].data_ptr(),'scale_ptr':None if f['scales'] is None else f['scales'].data_ptr()} for k,f in fixtures.items()})
    def call(arm,lane):
     f=fixtures[(arm,lane)];ex=experts[(arm,lane)]
     with lanecontext(arm,lane,counts):
      aq,asc,meta,newids,neww=f['pf'].prepare(f['x'],f['w'],f['ids'],G,mapping,False,ex.quant_config,defer_input_quant=True)
      assert meta is None and newids is not None and neww is not None
      assert asc.dtype==torch.int32 and aq.dtype==torch.float8_e4m3fn
      last_fields[(arm,lane)]=(aq,neww,newids,asc)
      ex.apply(f['partial'],aq,layer.w13_weight,layer.w2_weight,neww,newids,MoEActivation.SILU,G,mapping,asc,None,f['ws'][0],f['ws'][1],meta,False)
      f['pf'].finalize(f['out'],f['partial'],neww,newids,False,ex.finalize_weight_and_reduce_impl())
    def runboth(arm):call(arm,0);call(arm,1)
    def poison(arm,graph_fields=None):
     # No stalezero result can qualify a missed store. Poison outside graphs,
     # then synchronize before side-stream inference. Guards remain untouched.
     for lane in (0,1):
      f=fixtures[(arm,lane)]
      f['out'].fill_(float('nan'));f['partial'].fill_(float('nan'))
      f['qbytes'].fill_(165);f['scales'].fill_(-2147483648)
      if arm=='packet':
       f['packet'].fill_(165)
       for t in f['unpacked']:t.view(torch.uint8).fill_(165)
       if 'captured_gathered' in f:f['captured_gathered'].fill_(165)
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
      if arm=='packet':fixtures[(arm,lane)]['captured_gathered']=fixtures[(arm,lane)]['pf'].gathered
      
      signatures[(arm,lane)]=tuple(t.data_ptr() if t is not None else None for t in fields)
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
        f=fixtures[(arm,lane)];eager[(arm,lane)]={'out':f['out'].clone(),'all_partial':f['partial'].clone(),'partial':f['partial'][sampleids].cpu()}
        if arm=='packet':
         def inspect_eager_packet():
          epacket=independent_packet(expected[lane][3],expected[lane][4],expected[lane][1],expected[lane][2])
          assert torch.equal(f['pf'].gathered.cpu(),epacket),'Eager packet bytes mismatch'
          lo=sum(counts[:rank]);assert torch.equal(f['packet'].cpu(),epacket[lo:lo+n]),'Local eager packet bytes mismatch'
         coordinated(f'{caseindex}/{str(dtype)}/{lane}/{kind}/{generation}/eagerpacket',inspect_eager_packet)
        if arm in arms:
         localq,localscale=independent_qfields(hostfixture(counts,rank,lane,kind,generation,dtype)[0])
         fieldchecks[(arm,lane)]={'local_eager_qbytes_exact':torch.equal(f['qbytes'].cpu(),localq),'local_eager_scalewords_exact':torch.equal(f['scales'].cpu(),localscale)}
      # Each arm's entire2lanegraph runs to completion before the otherarm.
      # This is notnativeDBO concurrencyqualification.
      for arm in arms:
       poison(arm,graphfields)
       with torch.cuda.stream(streams[arm]):graphs[arm].replay()
       streams[arm].synchronize()
      for lane in (0,1):
       control=metric(fixtures[('packet',lane)]['out'],fixtures[('multi',lane)]['out'])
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
         if arm=='packet':
          epacket=independent_packet(qb,ss,ww,ii);lo=sum(counts[:rank])
          assert torch.equal(f['packet'].cpu(),epacket[lo:lo+n]),'Local graph packet bytes mismatch'
          assert torch.equal(f['captured_gathered'].cpu(),epacket),'Gathered graph packet bytes mismatch'
         nolocal=~((ii>=start)&(ii<start+E)).any(-1);nolocal_gpu=nolocal.to(dev)
         # Full outputs, not just selected active rows: never miss invalid rows.
         assert bool(torch.isfinite(f['partial']).all() and torch.isfinite(f['out']).all())
         assert bool(torch.isfinite(eager[(arm,lane)]['all_partial']).all() and torch.isfinite(eager[(arm,lane)]['out']).all())
         assert torch.count_nonzero(f['partial'][nolocal_gpu])==0 and torch.count_nonzero(eager[(arm,lane)]['all_partial'][nolocal_gpu])==0
         local_invalid=(~(ii>=0).any(-1))[sum(counts[:rank]):sum(counts[:rank])+n].to(dev)
         assert torch.count_nonzero(f['out'][local_invalid])==0 and torch.count_nonzero(eager[(arm,lane)]['out'][local_invalid])==0
         if kind=='zero':
          assert all(torch.count_nonzero(z)==0 for z in (f['partial'],f['out'],eager[(arm,lane)]['all_partial'],eager[(arm,lane)]['out']))
         ge=metric(f['out'],eager[(arm,lane)]['out']);assert passed(ge)
         partial=f['partial'][sampleids].cpu();pcmp=metric(partial,recipes[lane]);ucmp=metric(partial,unquants[lane])
         assert passed(pcmp),'LocalHummingrecipe mismatch '+str(pcmp)
         if kind=='clamp' and rank==0:assert clampcounts[lane]>0
         if kind=='owner0' and rank!=0:assert torch.count_nonzero(partial)==0
         return {'partial':partial,'recipe':recipes[lane].to(torch.bfloat16),'unquant':unquants[lane],'local_recipe':pcmp,'unquant_diagnostic':ucmp,'graph_eager':ge}
        sampled=coordinated(f'{caseindex}/{str(dtype)}/{arm}/{lane}/{kind}/{generation}/local',inspect)
        allsample=[None]*4;dist.all_gather_object(allsample,sampled,group=cpu_group)
        def check_rs():
         actualsum=sum(z['partial'].double() for z in allsample).to(torch.bfloat16)
         recipesum=sum(z['recipe'].double() for z in allsample).to(torch.bfloat16)
         unquantsum=sum(z['unquant'].double() for z in allsample)
         out=f['out'][:args.oracle_rows].cpu()
         rs=metric(out,actualsum[ownsel]);recipe=metric(out,recipesum[ownsel]);unquant=metric(out,unquantsum[ownsel])
         assert passed(rs,.02,.999),'NativeRS mismatch '+str(rs)
         assert passed(recipe),'Completeindependentrecipe mismatch '+str(recipe)
         return {'native_RS_CPU_sum':rs,'complete_independent_recipe':recipe,'complete_unquant_diagnostic':unquant}
        checks=coordinated(f'{caseindex}/{str(dtype)}/{arm}/{lane}/{kind}/{generation}/RS',check_rs)
        row={'counts':counts,'dtype':str(dtype),'arm':arm,'lane':lane,'route':kind,'generation':generation,'passed':True,
             'AG_fields_byte_exact':True,'packet_byte_exact':arm=='packet','all_output_finite':True,'poisoned_before_eager_and_graph':True,'all_no_local_partial_zero':True,'input_immutable':True,'guards':True,'owners_disjoint':True,
             'sample_global_rows':sampleids,'clamped_values':clampcounts[lane],
             'local_recipe':sampled['local_recipe'],'unquant_local_diagnostic':sampled['unquant_diagnostic'],
             'graph_eager':sampled['graph_eager'],'packet_vs_multi':control,
             'local_prequant_fields':fieldchecks.get((arm,lane)),**checks}
        report['records'].append(row);emit('numeric',**row)
    fill('global',3);torch.cuda.synchronize();timings={arm:[] for arm in arms};timingorder=[]
    # PairedABBA fullcollective+compute makespan; maxrankperiteration.
    for _ in range(args.rounds):
     for arm in ('multi','packet','packet','multi'):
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
         ABBA_order=timingorder,packet_speedup=med['multi']/med['packet'],
         scope='twoLaneQuantPackOrMultiAGUnpackHummingNativeBF16RSsameStream',official_tps=None)
    del graphs,graphfields,fixtures,owners,eager,before;torch.cuda.synchronize();dist.barrier(group=cpu_group)
  assert all(hashlib.sha256(v.numpy().tobytes()).hexdigest()==hostsha[k] for k,v in host.items())
  flags=[None]*4;dist.all_gather_object(flags,True,group=cpu_group);assert all(flags)
  report.update(passed=True,single_packet_scope='one native AGV API; ragged may use4NCCLbroadcasts',native_DBO_threads_qualified=False,full_model_qualified=False,formal_score=None)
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
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpu-check',action='store_true');p.add_argument('--run-gpu',action='store_true');p.add_argument('--output',type=Path);p.add_argument('--model',type=Path,default=Path('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731'));p.add_argument('--shapes',default='80,80,80,80;40,40,40,40');p.add_argument('--routes',default='global,owner0,skew,clamp,zero,invalid');p.add_argument('--cpu-threads',type=int,default=4);p.add_argument('--oracle-rows',type=int,choices=[1,2],default=2);p.add_argument('--rounds',type=int,default=3);p.add_argument('--iterations',type=int,default=10);p.add_argument('--timeout',type=int,default=600);p.add_argument('--rel',type=float,default=.06);p.add_argument('--cos',type=float,default=.998)
 a=p.parse_args();assert a.rel<=.06 and a.cos>=.998
 assert set(a.routes.split(','))<=set(['global','owner0','skew','clamp','zero','invalid']);assert a.rounds>=3 and a.iterations>0
 assert all(min(v)>=a.oracle_rows for v in parse_shapes(a.shapes))
 if a.cpu_check:cpu_check(a)
 else:assert a.output is not None;run(a)
