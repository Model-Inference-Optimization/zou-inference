#!/usr/bin/env python3
"""UNRUN proposal: deferred Humming vs prequantized Humming native local MoE chains.

Includes native no-DP prepare/finalize, prequantize/permute/GEMMs/unpermute.
Does NOT include inter-GPU AG/RS, model attention/shared experts, or formal bench.
Run only by root after exclusively releasing the explicitly selected GPU0-3.
"""
from pathlib import Path
import argparse,contextlib,functools,hashlib,importlib.util,json,os,statistics,struct,subprocess,sys,time,traceback
H,I,E,G,K=4096,2048,64,256,6
ROOT=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
PINS={
 'vllm/model_executor/layers/fused_moe/oracle/mxfp4.py':'c78e59c30c6cd9e61c3504e185e600193349cb3cd72315c76375def9994214a6',
 'vllm/model_executor/layers/quantization/utils/humming/moe.py':'2ba704b9cf61ab4b0f9b0b3c68494f9c23470cd8c5e1e5859a507c45df12bbe2',
 'vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py':'411d19be9975f6311ed3bd1ae7f76572fcd1f4cb42c1ece9daad4bb224f336c8',
 'vllm/model_executor/layers/fused_moe/prepare_finalize/no_dp_ep.py':'1f3c0bc71e01209690e787c52554eb358ae56eb78b730a9572ba047f8ba2593b',
 'vllm/model_executor/layers/fused_moe/moe_permute_unpermute.py':'de4992019d88ef8fa1f162ac55466b0fc8137eecc8fc59292eb282c3af5f167f',
 'vllm/model_executor/layers/fused_moe/modular_kernel.py':'0692f353e2ba6596c1d4abbad549b533e6838d0f8153b186686a9514c98b9b0a',
 'vllm/v1/worker/workspace.py':'94f300f4999e7f1872f33cabeb22ccc1276323273d34b6771f0aa284c65c5233',
 'vllm/model_executor/layers/fused_moe/config.py':'2c2c837ebcca94d3d0bbb366a6b3b025bb0fc5a2ca8e4c10e04d303b42fc88b6',
 'humming/config/mma.py':'426a3a55008f16dff8890650e4961d5571f37941c0b56be511507c1f47b500b6',
 'humming/tune/sm120.py':'6433bbd30f730b52b40b724e86b01f8a085bdc05c79151e331908ee04b36dbc0',
 'humming/forward.py':'0bacc502c43919cc573505f507af699f33db700f1029c4668fb1c26df9544b36',
 'humming/ops/input.py':'004c8cbcdd46d9335e6499fd1498d8d520c9e29b441f332347ff5304c15de937',
 'humming/config/config.py':'00eceae9c35e0402b33a214c24ace7f3079a519f91161332faa3e83fba1297ae',
 'humming/kernel/process_input.py':'bcc24dd9113b3ec912e7e2f52c4e03f5eda1ac3fa9654e111d53bb088ebfc912',
 'humming/include/humming/kernel/process_input/quantization.cuh':'42c48fa3b7497f66a93947f6d281433eac14d5cda6dc4dd6698ba7c9bb3ed0e4',
 'humming/include/humming/kernel/process_input.cuh':'244f4bf777170fa5887e6a37f4d5b36397a5c1b632aae428637e7faab5e2a85b',
 'vllm/model_executor/layers/quantization/utils/humming/activation.py':'d4dce893f13ec2edb6ef6b8cf15f4bcb1ed2f5f870feeaa32250fc4c7dcf05f9'}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def raw_tensor(model,index,key):
 p=model/index[key]
 with p.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0];hdr=json.loads(f.read(n));spec=hdr[key]
  a,b=spec['data_offsets'];f.seek(8+n+a);raw=f.read(b-a)
 assert len(raw)==b-a
 return raw,spec

def cpu_e4m3_rn(torch, x):
 """Independent finite E4M3 table + RN/ties-even; CPU tensors only.
 No torch.float8 cast, backend quantizer, or native reference helper used.
 """
 assert x.device.type == 'cpu'
 code=torch.arange(127,dtype=torch.int64)
 exponent=(code>>3)-7;fraction=(code&7).float()
 values=torch.where(code<8,code.float()*(2.**-9),torch.ldexp(1.+fraction/8.,exponent.to(torch.int32)))
 a=x.float().abs().clamp(max=448.);hi=torch.searchsorted(values,a.contiguous()).clamp(max=126);lo=(hi-1).clamp(min=0)
 dl=a-values[lo];dh=values[hi]-a
 pickhi=(dh<dl)|((dh==dl)&((hi&1)==0))
 q=values[torch.where(pickhi,hi,lo)]
 return torch.copysign(q,x.float())

def cpu_mxfp8_qdq(torch, x, backend):
 """Independent dynamic K32 UE8M0 ceil scale and E4M3 RN payload.
 Humming floors rawscale1e-30; B12X maps a zero block to zero scale.
 Both yield exactzero payload/dequant for allzero blocks.
 """
 assert x.device.type=='cpu' and x.shape[-1]%32==0 and backend in ('humming','b12x')
 b=x.float().reshape(-1,x.shape[-1]//32,32);amax=b.abs().amax(-1,keepdim=True)
 raw=(amax/448.).clamp_min(1e-30) if backend=='humming' else amax*torch.tensor(1./448.,dtype=torch.float32)
 # frexp positive z=m*2**e, .5<=m<1. Least power2>=z is e-1
 # iff m==.5; otherwise e. This avoids log2 rounding at exact boundaries.
 mant,exp=torch.frexp(raw);power=exp-(mant==.5).to(exp.dtype)
 rounded=torch.ldexp(torch.ones_like(raw),power);rounded=torch.where(raw==0,torch.zeros_like(rounded),rounded)
 inv=torch.where(rounded==0,torch.zeros_like(rounded),rounded.reciprocal())
 return (cpu_e4m3_rn(torch,b*inv)*rounded).reshape(x.shape)

def cpu_recipe_selftest(torch):
 """CPU only validation against dtype conversions, not backend helpers."""
 values=torch.arange(127,dtype=torch.uint8).view(torch.float8_e4m3fn).float()
 mid=(values[:-1]+values[1:])/2
 probe=torch.cat([values,mid,-mid,torch.nextafter(mid,torch.full_like(mid,float('inf'))),torch.nextafter(mid,torch.full_like(mid,-float('inf'))),torch.randn(10000)*200,torch.tensor([0.,-0.,448.,-448.,1e10,-1e10])])
 reference=probe.clamp(-448,448).to(torch.float8_e4m3fn).float()
 assert torch.equal(cpu_e4m3_rn(torch,probe),reference),'Independent E4M3 ties-even table selfcheck failed'
 zero=torch.zeros(2,64)
 assert all(torch.equal(cpu_mxfp8_qdq(torch,zero,b),zero) for b in ('humming','b12x'))
 # Exact positive powers2 and adjacent representable scales exercise ceil.
 test=torch.tensor([2.**k for k in range(-20,10)],dtype=torch.float32)
 for backend in ('humming','b12x'):
  x=torch.stack([test*448.,torch.nextafter(test*448.,torch.full_like(test,float('inf'))),torch.nextafter(test*448.,torch.zeros_like(test))],dim=1).reshape(-1,1).repeat(1,32)
  y=cpu_mxfp8_qdq(torch,x,backend)
  assert bool(torch.isfinite(y).all()) and bool((y-x).abs().le(x.abs()*.04+1e-12).all())
 return {'passed':True,'e4m3_cases':len(probe),'ties_even':True,'zero_exact':True,'cuda_initialized':torch.cuda.is_initialized()}

def run(args):
 # All guards precede torch/humming imports, which may initialize the runtime.
 assert args.run_gpu and args.gpu in range(4)
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(args.gpu),'Exactly one physical0-3 GPU required'
 assert os.environ.get('TASK4_RUNTIME') in (None,'0') and not os.environ.get('PYTHONPATH')
 assert not any(k.startswith('TASK3_') for k in os.environ),'No injected serving patches'
 assert not os.environ.get('VLLM_HUMMING_INPUT_QUANT_CONFIG'),'No hidden schema override'
 assert not os.environ.get('WORLD_SIZE'),'This is a single-GPU local-shard screen'
 for key in ['HUMMING_CACHE_DIR','HUMMING_TMP_DIR','TRITON_CACHE_DIR','B12X_COMPILE_CACHE_DIR']:
  assert os.environ.get(key) and Path(os.environ[key]).resolve().is_relative_to(ROOT/'runtime/cache'),'Fresh isolated cache required '+key
 assert args.output.resolve().is_relative_to(ROOT/'results') and not args.output.exists()
 busy=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
 assert not busy,'Selected GPU busy; this script never signals processes'
 args.output.mkdir(parents=True)
 report={'passed':False,'unrun_proposal':False,'scope':'oneGPUlocalexpertchain, noAG/RS/model/officialscore','gpu':args.gpu,'script_sha256':sha(__file__),'cases':[]}
 def emit(stage,**kw):
  row={'stage':stage,**kw}
  with (args.output/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  print(json.dumps(row),flush=True)
 try:
  import torch,vllm
  S=Path(vllm.__file__).resolve().parent.parent
  for rel,digest in PINS.items():assert sha(S/rel)==digest,'Native source drift '+rel
  from humming.forward import may_process_input
  from vllm.config import VllmConfig,set_current_vllm_config
  from vllm.forward_context import set_forward_context
  from vllm.v1.worker.workspace import init_workspace_manager,use_workspace_lane,current_workspace_manager
  from vllm.model_executor.layers.fused_moe.activation import MoEActivation
  from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig,FusedMoEParallelConfig
  from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import MoEPrepareAndFinalizeNoDPEPModular
  from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingGroupedExperts
  from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend,convert_weight_to_mxfp4_moe_kernel_format,make_mxfp4_moe_quant_config,select_deepseek_v4_mxfp4_moe_backend
  from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
  torch.set_num_threads(args.cpu_threads);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
  report['independent_recipe_cpu_selftest']=cpu_recipe_selftest(torch)
  torch.cuda.set_device(0);dev=torch.device('cuda',0);props=torch.cuda.get_device_properties(dev)
  assert (props.major,props.minor)==(12,0)
  vcfg=VllmConfig();stack=contextlib.ExitStack();stack.enter_context(set_current_vllm_config(vcfg))
  init_workspace_manager(dev,num_ubatches=1,num_lanes=4)
  config=json.loads((args.model/'config.json').read_text());assert config['swiglu_limit']==10.0
  index=json.loads((args.model/'model.safetensors.index.json').read_text())['weight_map']
  host={k:[] for k in ['w13','w2','s13','s2']};inventory=[]
  for eid in range(args.start_expert,args.start_expert+E):
   parts={}
   for mat in ['w1','w3','w2']:
    parts[mat]={}
    for field in ['weight','scale']:
     key=f'layers.0.ffn.experts.{eid}.{mat}.{field}';raw,sp=raw_tensor(args.model,index,key)
     assert sp['dtype'] in (('I8','U8') if field=='weight' else ('F8_E8M0',)),(key,sp)
     parts[mat][field]=torch.frombuffer(bytearray(raw),dtype=torch.uint8).reshape(sp['shape']).clone()
     inventory.append({'key':key,'shape':sp['shape'],'dtype':sp['dtype'],'sha256':hashlib.sha256(raw).hexdigest()})
   # vLLM checkpoint map w1=gate, w3=up; canonical w13=[gate;up].
   # Native B12X calls this layout w31 (reference.py _gated_row_slices).
   host['w13'].append(torch.cat([parts['w1']['weight'],parts['w3']['weight']],0))
   host['s13'].append(torch.cat([parts['w1']['scale'],parts['w3']['scale']],0))
   host['w2'].append(parts['w2']['weight']);host['s2'].append(parts['w2']['scale'])
  host={k:torch.stack(x).contiguous() for k,x in host.items()}
  assert host['w13'].shape==(E,2*I,H//2) and host['w2'].shape==(E,H,I//2)
  hostsha={k:hashlib.sha256(t.numpy().tobytes()).hexdigest() for k,t in host.items()}
  report.update(source_pins=PINS,weights_inventory=inventory,host_shard_sha256=hostsha,device=props.name,activation='MXFP8group32E8M0, independent error measured',full_model_accuracy_established=False)
  mapping=torch.full((G,),-1,device=dev,dtype=torch.int32);mapping[args.start_expert:args.start_expert+E]=torch.arange(E,device=dev,dtype=torch.int32)
  pc=FusedMoEParallelConfig(tp_size=1,pcp_size=1,dp_size=4,ep_size=4,tp_rank=0,pcp_rank=0,dp_rank=args.start_expert//64,ep_rank=args.start_expert//64,sp_size=1,use_ep=True,all2all_backend='allgather_reducescatter',enable_eplb=False)
  def mc(backend):return FusedMoEConfig(num_experts=G,num_logical_experts=G,experts_per_token=K,num_local_experts=E,hidden_dim=H,intermediate_size=I,activation=MoEActivation.SILU,device=dev,routing_method=__import__('vllm.model_executor.layers.fused_moe.config',fromlist=['RoutingMethodType']).RoutingMethodType.DeepseekV4,moe_parallel_config=pc,in_dtype=torch.bfloat16,router_logits_dtype=torch.float32,moe_backend=backend,swiglu_limit=10.,max_num_tokens=max(args.rows))
  def layer(cfg):
   l=torch.nn.Module();l.moe_config=cfg;l.params_dtype=torch.bfloat16;l.num_experts=E;l.global_num_experts=G;l.layer_name='model.layers.0.ffn.experts';l.activation=MoEActivation.SILU;l.swiglu_limit=10.;l.apply_router_weight_on_input=False;l.expert_map=mapping
   for attr,key in [('w13_weight','w13'),('w2_weight','w2'),('w13_weight_scale','s13'),('w2_weight_scale','s2')]:l.register_parameter(attr,torch.nn.Parameter(host[key].to(dev).clone(),requires_grad=False))
   return l
  hm=mc('humming');hl=layer(hm)
  backend,selected=select_deepseek_v4_mxfp4_moe_backend(hm);assert backend==Mxfp4MoeBackend.HUMMING
  assert selected is HummingGroupedExperts,'Oracle picked a different native class; review instead of guess'
  vals=convert_weight_to_mxfp4_moe_kernel_format(backend,hl,hl.w13_weight,hl.w2_weight,hl.w13_weight_scale,hl.w2_weight_scale,activation=MoEActivation.SILU,activation_key=kMxfp8Dynamic)
  hq=make_mxfp4_moe_quant_config(backend,hl.w13_weight_scale,hl.w2_weight_scale,swiglu_limit=10.,layer=hl)
  for name,c in hl.humming_configs.items():
   assert c.a_dtype.num_bits==8 and c.b_dtype.num_bits==4 and c.input_scale_group_size==32
   assert c.weight_scale_group_size==32 and not c.pad_shape_n and not c.pad_shape_k
   assert str(c.as_dtype)=='float8e8m0' and c.input_quant_mode.should_quantize and not c.input_quant_mode.has_secondary_scale
  engines={}
  for lane in (0,1):
   for name,slot in [('deferred',lane),('prequant',2+lane)]:
    ex=HummingGroupedExperts(hm,hq);assert ex.activation_config.clamp_limit==10.;assert ex.expects_unquantized_inputs
    assert not ex.compute_config.get('use_m_major_input_scale',False),'Rowmajor packed scales required'
    engines[(name,lane)]=(ex,MoEPrepareAndFinalizeNoDPEPModular(),hl,slot)
  report['humming_config']={k:str(v) for k,v in hl.humming_configs.items()}
  emit('constructed',native_humming_selected=selected.__name__,e64=True,global_experts=G,layout='gatew1/upw3',clamp=10.)
  def guard(shape,dtype):
   n=1
   for z in shape:n*=z
   owner=torch.full((n+4096,),7,dtype=dtype,device=dev);return owner,owner[2048:-2048].view(shape)
  def metric(a,b):
   x=a.float().flatten();y=b.float().flatten();nx=x.norm();ny=y.norm();zero=bool(ny==0)
   return {'relative_l2':float((x-y).norm()/ny.clamp_min(1e-20)),'cosine':float(torch.dot(x,y)/(nx*ny).clamp_min(1e-20)) if not zero else float(torch.equal(x,y)),'max_abs':float((x-y).abs().max()),'finite':bool(torch.isfinite(x).all()),'ref_norm':float(ny),'reference_zero':zero,'actual_exact_zero':bool(torch.count_nonzero(x)==0)}
  def passed(m,rel=args.rel,cos=args.cos):
   if m['reference_zero']:return m['finite'] and m['actual_exact_zero']
   return m['finite'] and m['relative_l2']<=rel and m['cosine']>=cos
  # Independent original-packed-FP4 decode; no native backend dequant helpers.
  lut=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],dtype=torch.float32)
  def dequant(p,s):
   nib=torch.stack([p&15,p>>4],dim=-1).reshape(p.shape[0],p.shape[1]*2).long()
   return lut[nib]*torch.exp2(s.float()-127.).repeat_interleave(32,dim=1)
  @functools.lru_cache(maxsize=64)
  def expanded_expert(eid):
   # Up to ~6 GiB host RAM, private and never persisted; avoids redecoding
   # the same original weights for each changed-input/route fixture.
   return dequant(host['w13'][eid],host['s13'][eid]),dequant(host['w2'][eid],host['s2'][eid])
  def oracle(x,ids,weights):
   # FP32 source-weight oracle intentionally excludes activation quantization.
   # Error includes backend A1/A2 quantization, accumulation and BF16 boundaries.
   out=torch.zeros((len(x),H),dtype=torch.float32);clamp_count=0
   lids=ids.long()-args.start_expert
   for eid in sorted(set(lids[(lids>=0)&(lids<E)].flatten().tolist())):
    active=(lids==eid).any(1);w,d=expanded_expert(eid);z=x[active].float()@w.T
    g,u=z[:,:I],z[:,I:];clamp_count+=int(((g>10)|(u.abs()>10)).sum())
    inter=torch.nn.functional.silu(g.clamp(max=10))*u.clamp(-10,10)
    out[active]+=(inter@d.T)*(weights*(lids==eid)).sum(1)[active,None]
   return out,clamp_count
  def recipe_oracle(x,ids,weights):
   # Both paths execute the unchanged Humming precision recipe.
   lids=ids.long()-args.start_expert;out=torch.zeros((len(x),H),dtype=torch.float32)
   xq=cpu_mxfp8_qdq(torch,x,'humming')
   for eid in sorted(set(lids[(lids>=0)&(lids<E)].flatten().tolist())):
    active=(lids==eid).any(1);w,d=expanded_expert(eid);rw=(weights*(lids==eid)).sum(1)[active,None]
    z=(xq[active]@w.T).to(torch.bfloat16).float()
    gate=z[:,:I].clamp(max=10);up=z[:,I:].clamp(-10,10)
    inter=torch.nn.functional.silu(gate)*up
    iq=cpu_mxfp8_qdq(torch,inter,'humming');down=(iq@d.T).to(torch.bfloat16).float()
    out[active]+=down*rw
   return out
  def independent_qfields(x):
   # Independent original CPU E4M3 payload codes and E8M0 packed words.
   b=x.float().reshape(len(x),H//32,32);raw=(b.abs().amax(-1)/448.).clamp_min(1e-30)
   mant,exp=torch.frexp(raw);power=exp-(mant==.5).to(exp.dtype);sf=(power+127).to(torch.int32)
   scale=torch.ldexp(torch.ones_like(raw),power)
   q=cpu_e4m3_rn(torch,b/scale[:,:,None]).reshape(len(x),H)
   # CPU float8 conversion is independently verified by recipe selftest and
   # serves only encoding of already-rounded representable E4M3 values here.
   qb=q.to(torch.float8_e4m3fn).view(torch.uint8)
   s=sf.view(len(x),H//128,4);packed=s[:,:,0]|(s[:,:,1]<<8)|(s[:,:,2]<<16)|(s[:,:,3]<<24)
   return qb,packed
  records=[]
  for rows in sorted(args.rows,reverse=True):
   for dtype in (torch.int32,torch.int64):
    fixtures=[]
    for lane in (0,1):
     x=torch.empty((rows,H),device=dev,dtype=torch.bfloat16);ids=torch.empty((rows,K),device=dev,dtype=dtype);tw=torch.empty((rows,K),device=dev,dtype=torch.float32)
     ops={};owners=[]
     for name in ('deferred','prequant'):
      ex,pf,l,slot=engines[(name,lane)];sh=ex.workspace_shapes(rows,H,H,K,G,E,None,MoEActivation.SILU)
      ws=[]
      for shape in sh[:2]:o,v=guard(shape,torch.bfloat16);owners.append(o);ws.append(v)
      oo,out=guard((rows,H),torch.bfloat16);fo,fused=guard((rows,H),torch.bfloat16);owners.extend([oo,fo])
      qo,qbytes=guard((rows,H),torch.uint8);so,scales=guard((rows,H//128),torch.int32);owners.extend([qo,so]);q=qbytes.view(torch.float8_e4m3fn)
      def call(ex=ex,pf=pf,l=l,slot=slot,ws=ws,fused=fused,out=out,x=x,ids=ids,tw=tw,name=name,q=q,scales=scales):
       with use_workspace_lane(slot),set_forward_context(None,vcfg,num_tokens=rows):
        if name=='prequant':
         aq,asc,second=may_process_input(ex.humming_configs['w13'],inputs=x,outputs=q,group_scales=scales,layout='normal',m_major_scale=False)
         assert aq.data_ptr()==q.data_ptr() and asc.data_ptr()==scales.data_ptr() and second is None,'Prequant must use explicit persistent owners'
         assert aq.dtype==torch.float8_e4m3fn and asc.dtype==torch.int32 and asc.shape==(rows,H//128)
         meta=None
        else:
         aq,asc,meta,newids,newtw=pf.prepare(x,tw,ids,G,mapping,False,ex.quant_config,defer_input_quant=ex.expects_unquantized_inputs)
         assert newids is None and newtw is None and asc is None
        ex.apply(fused,aq,l.w13_weight,l.w2_weight,tw,ids,MoEActivation.SILU,G,mapping,asc,None,ws[0],ws[1],meta,False)
        pf.finalize(out,fused,tw,ids,False,ex.finalize_weight_and_reduce_impl())
       return out
      ops[name]={'call':call,'out':out,'slot':slot,'qbytes':qbytes,'scales':scales}
     fixtures.append({'x':x,'ids':ids,'weights':tw,'ops':ops,'owners':owners,'stream':torch.cuda.Stream()})
    def fill(f,lane,kind,generation):
     gen=torch.Generator(device='cpu').manual_seed(731+rows*3+generation*41+lane*7)
     scale={'global':.25,'owned':.5,'foreign':.5,'skew':1.,'clamp':64.,'zero':0.,'invalid':.25}[kind]
     f['x'].copy_(torch.randn((rows,H),generator=gen).to(torch.bfloat16)*scale)
     rid=torch.rand((rows,G),generator=gen).topk(K,-1).indices
     if kind in ('owned','clamp','zero'):rid=args.start_expert+torch.rand((rows,E),generator=gen).topk(K,-1).indices
     if kind=='foreign':rid=(args.start_expert+E+torch.rand((rows,G-E),generator=gen).topk(K,-1).indices)%G
     if kind=='skew':rid=args.start_expert+(torch.arange(K)[None,:]+generation*7+lane)%E;rid=rid.expand(rows,-1)
     if kind=='invalid':rid[::2]=-1
     w=torch.rand((rows,K),generator=gen);w/=w.sum(-1,keepdim=True)
     f['ids'].copy_(rid.to(dtype));f['weights'].copy_(w)
    for lane,f in enumerate(fixtures):
     fill(f,lane,'global',0)
     with torch.cuda.stream(f['stream']):
      for _ in range(3):
       for op in f['ops'].values():op['call']()
     f['stream'].synchronize()
     for name,op in f['ops'].items():
      graph=torch.cuda.CUDAGraph()
      with torch.cuda.graph(graph,stream=f['stream']):op['call']()
      op['graph']=graph
    # Changed input/routes, both lanes active concurrently, no host serialize.
    for kind in ['global','owned','foreign','skew','clamp','zero','invalid']:
     for generation in (0,1):
      for lane,f in enumerate(fixtures):fill(f,lane,kind,generation)
      torch.cuda.synchronize();before=[[t.clone() for t in (f['x'],f['ids'],f['weights'])] for f in fixtures]
      eager=[]
      for f in fixtures:
       with torch.cuda.stream(f['stream']):
        for op in f['ops'].values():op['call']()
      torch.cuda.synchronize()
      for f in fixtures:eager.append({name:op['out'].clone() for name,op in f['ops'].items()})
      for f in fixtures:
       with torch.cuda.stream(f['stream']):
        for op in f['ops'].values():op['graph'].replay()
      torch.cuda.synchronize()
      for lane,f in enumerate(fixtures):
       assert all(torch.equal(t,b) for t,b in zip((f['x'],f['ids'],f['weights']),before[lane])),'Input mutation'
       assert all(bool((o[:2048]==7).all()) and bool((o[-2048:]==7).all()) for o in f['owners']),'Guard corruption'
       checks={name:metric(op['out'],eager[lane][name]) for name,op in f['ops'].items()}
       assert all(passed(c) for c in checks.values()),('graph/eager',checks)
       selected_rows=torch.nonzero(((f['ids']>=args.start_expert)&(f['ids']<args.start_expert+E)).any(1)).flatten()[:args.oracle_rows]
       if len(selected_rows)==0:selected_rows=torch.arange(min(args.oracle_rows,rows),device=dev)
       ref,clamped=oracle(f['x'][selected_rows].cpu(),f['ids'][selected_rows].cpu(),f['weights'][selected_rows].cpu())
       refchecks={name:metric(op['out'][selected_rows].cpu(),ref) for name,op in f['ops'].items()}
       recipe=recipe_oracle(f['x'][selected_rows].cpu(),f['ids'][selected_rows].cpu(),f['weights'][selected_rows].cpu())
       recipechecks={name:metric(op['out'][selected_rows].cpu(),recipe) for name,op in f['ops'].items()}
       cpuq,cpus=independent_qfields(f['x'].cpu())
       fields={'qbytes_exact':torch.equal(f['ops']['prequant']['qbytes'].cpu(),cpuq),'scale_packed_exact':torch.equal(f['ops']['prequant']['scales'].cpu(),cpus)}
       control=metric(f['ops']['prequant']['out'],f['ops']['deferred']['out'])
       row={'rows':rows,'dtype':str(dtype),'lane':lane,'distribution':kind,'generation':generation,'graph_eager':checks,'prequant_vs_deferred':control,'prequant_fields_oracle':fields,'source_fp32_oracle':refchecks,'source_fp32_diagnostic_pass':all(passed(c) for c in refchecks.values()),'same_precision_recipe_oracle':recipechecks,'oracle_rows':selected_rows.cpu().tolist(),'clamped_values':clamped,'passed':all(passed(c) for c in recipechecks.values()) and passed(control,.03,.999) and all(fields.values())}
       with (args.output/'records.jsonl').open('a') as fobj:fobj.write(json.dumps(row)+'\n')
       records.append(row);emit('numeric',**{k:row[k] for k in ['rows','dtype','lane','distribution','generation','passed']})
       assert row['passed'],('Independent original-FP4 sameprecision recipe oracle failed; stop',row)
       if kind=='clamp':assert clamped>0,'Clamp fixture did not activate actual clamp; do not claim coverage'
    def timing(name):
     # Two-lane makespan (joined on caller default stream), equal backend work.
     samples=[]
     for _ in range(args.rounds):
      a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record()
      for f in fixtures:f['stream'].wait_event(a)
      for _ in range(args.iterations):
       for f in fixtures:
        with torch.cuda.stream(f['stream']):f['ops'][name]['graph'].replay()
      for f in fixtures:torch.cuda.current_stream().wait_stream(f['stream'])
      b.record();b.synchronize();samples.append(a.elapsed_time(b)/args.iterations)
     return {'samples_ms':samples,'median_ms':statistics.median(samples)}
    for lane,f in enumerate(fixtures):fill(f,lane,'global',3)
    torch.cuda.synchronize();times={name:timing(name) for name in ['deferred','prequant']};times2={name:timing(name) for name in ['prequant','deferred']}
    emit('timing',rows=rows,dtype=str(dtype),first=times,reverse=times2,scope='twoLaneLocalChainOnlyNoAGRS',prequant_speedup=statistics.mean([times['deferred']['median_ms'],times2['deferred']['median_ms']])/statistics.mean([times['prequant']['median_ms'],times2['prequant']['median_ms']]))
    del fixtures;torch.cuda.synchronize()
  assert all(hashlib.sha256(t.numpy().tobytes()).hexdigest()==hostsha[k] for k,t in host.items())
  report.update(passed=True,cases=records,independent_fp4_dequant_oracle=True,independent_same_precision_recipe_oracle=True,unquantized_error_diagnostic_retained=True,model_or_collective_qualified=False)
  emit('complete',passed=True,formal_benchmark=False)
 except BaseException as exc:
  report.update(error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc());raise
 finally:(args.output/'summary.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-gpu',action='store_true');p.add_argument('--gpu',type=int,choices=range(4),required=True);p.add_argument('--model',type=Path,default=Path('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731'));p.add_argument('--output',type=Path,required=True);p.add_argument('--start-expert',type=int,choices=[0,64,128,192],default=0);p.add_argument('--rows',type=int,nargs='+',default=[160,256,320]);p.add_argument('--cpu-threads',type=int,default=4);p.add_argument('--oracle-rows',type=int,default=2);p.add_argument('--rounds',type=int,default=5);p.add_argument('--iterations',type=int,default=10);p.add_argument('--rel',type=float,default=.06);p.add_argument('--cos',type=float,default=.998)
 a=p.parse_args();assert a.rows and all(x in [160,256,320] for x in a.rows);assert a.rounds>=3 and a.iterations>0 and 1<=a.oracle_rows<=4
 run(a)
