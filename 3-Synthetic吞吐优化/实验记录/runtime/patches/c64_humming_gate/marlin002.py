#!/usr/bin/env python3
"""UNRUN gate002: unchanged Marlin gate with staged CUDA synchronization diagnostics.
Only root may run after releasing physical GPU0. No launch/service integration.
Marlin numeric acceptance is an independent original-FP4 FP32 screen; it is NOT
an exact emulation of native BF16 stage boundaries or B12X atomic accumulation.
"""
from pathlib import Path
import argparse,contextlib,dataclasses,enum,functools,hashlib,json,os,statistics,struct,subprocess,sys,traceback
BASELINE_SCRIPT_SHA256='fbeb5e08df219680f942c88eeac97a9534e507525e905f06dc2171e37210210b'
H,I,E,G,K=4096,2048,64,256,6
ROOT=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
PINS={'vllm/model_executor/layers/fused_moe/experts/marlin_moe.py': '29e04ba6bf91193c6cb0c25708c6d18ebc7628490e070d02998fee9b8a503c42', 'vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py': 'c5c6d92c954d5a33fe5e0eecca74499f1ad22abc5f7f5df087104e186e465098', 'vllm/model_executor/layers/quantization/utils/marlin_utils.py': '07f7da25d5cc9f851ba3449e5c42c9df1c4f65c71fb32b56dc6d61ef5a19d1d0', 'vllm/model_executor/layers/fused_moe/oracle/mxfp4.py': 'c78e59c30c6cd9e61c3504e185e600193349cb3cd72315c76375def9994214a6', 'vllm/model_executor/layers/fused_moe/prepare_finalize/no_dp_ep.py': '1f3c0bc71e01209690e787c52554eb358ae56eb78b730a9572ba047f8ba2593b', 'vllm/model_executor/layers/fused_moe/config.py': '2c2c837ebcca94d3d0bbb366a6b3b025bb0fc5a2ca8e4c10e04d303b42fc88b6', 'vllm/model_executor/layers/fused_moe/activation.py': 'a5bf516ba3d32c5ede62ca0e5c3d74d585fa3ec6c157d1ea72a89e3b712d7ceb', 'vllm/model_executor/layers/fused_moe/topk_weight_and_reduce.py': '9bc42770a8add295f056dfe429e6c51d8ea6c9f9956bf98f468672323e80e49d', 'vllm/model_executor/layers/fused_moe/b12x.py': 'ad14c7eb3a9c83161de6b4e568085e6e7acc1a5dcc9b01e502bd66a1f8bd2a40', 'vllm/_custom_ops.py': '42849e6af9b40dfc77d1f47ce38e916c33ca37adf7acc98fc3b0c746010ab63b', 'vllm/model_executor/layers/fused_moe/utils.py': '790e92c13331440f06e43364689cfbdb47fb5ad19f8c1dff42ed32262a23ef00', 'vllm/model_executor/layers/fused_moe/moe_align_block_size.py': '2addb33632b611b4c0df21f2b874dc1124d2fc867785f19f05d4ce33d4b872c6', 'vllm/model_executor/layers/fused_moe/modular_kernel.py': '0692f353e2ba6596c1d4abbad549b533e6838d0f8153b186686a9514c98b9b0a', 'vllm/v1/worker/workspace.py': '94f300f4999e7f1872f33cabeb22ccc1276323273d34b6771f0aa284c65c5233', 'vllm/model_executor/layers/quantization/utils/marlin_utils_test.py': '3e4fb7150cb2e69458949c3c2734c2abe09698af77aef85fbab04ca1cbf10598', 'b12x/moe/fused_moe/api.py': '6c7250b005909825173474cd6628ed8f77d587134fa549e2bb18ebb1bf7196a4', 'b12x/moe/fused_moe/_impl.py': 'fdd204b790df0e237f52f1c2a754cc4e0433b701a7aacc20d8a0896c34a7b49e', 'b12x/_lib/intrinsics.py': '7b9a28dd3a4f6339c8fa9c15cdc327b8de23802f4b529cc8aded9b65f97f8e3b', 'b12x/moe/_shared/kernels/dynamic.py': '335bce6271c66989a08ea3a00b023e5a07a6746a459e4bd715c4a068f5ac638a', 'b12x/moe/_shared/kernels/w4a8_phase1.py': '224038306aca2f88944bc20910a85aeb812cce395439d5bfb85dda5100cb713c', 'b12x/moe/_shared/kernels/w4a8_phase2.py': 'cb2ff6c57857add68455d3490db41976bd692ed3e634dad8d0fe293dc29292fb'}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def raw_tensor(model,index,key):
 p=model/index[key]
 with p.open('rb') as f:
  n=struct.unpack('<Q',f.read(8))[0];hdr=json.loads(f.read(n));spec=hdr[key]
  a,b=spec['data_offsets'];f.seek(8+n+a);raw=f.read(b-a)
 assert len(raw)==b-a
 return raw,spec

def weight_perm():
 """Documented Marlin16x64 nibble permutation, locally reproduced for inversion.
 No native helper or native repacker is used by the inverse check.
 """
 perm=[]
 for i in range(32):
  base=[];col=i//4
  for block in (0,1):
   for row in (2*(i%4),2*(i%4)+1,2*(i%4+4),2*(i%4+4)+1):base.append(16*row+col+8*block)
  for j in range(4):perm.extend(x+256*j for x in base)
 interleave=(0,2,4,6,1,3,5,7)
 return [perm[a+j] for a in range(0,len(perm),8) for j in interleave]

def inverse_marlin_weight(torch,packed,n,k):
 """CPU reconstructs all original [N,K] FP4 nibbles from native packed int32."""
 assert packed.device.type=='cpu' and tuple(packed.shape)==(k//16,n*2)
 perm=torch.tensor(weight_perm(),dtype=torch.long);inv=torch.argsort(perm)
 nib=torch.stack([(packed.to(torch.int64)>>4*j)&15 for j in range(8)],-1).reshape(k//16,n*16)
 tiled=nib.reshape(-1,1024)[:,inv].reshape(k//16,n*16)
 return tiled.reshape(k//16,n//16,16,16).permute(0,2,1,3).reshape(k,n).T.contiguous().to(torch.uint8)

def original_nibbles(torch,packed):
 return torch.stack((packed&15,packed>>4),-1).reshape(packed.shape[0],packed.shape[1]*2)

def inverse_marlin_scales(torch,packed,n,k):
 """Undo byte-preserving four-lane and 8x8 permutations, no float conversion."""
 assert packed.device.type=='cpu' and tuple(packed.shape)==(k//32,n)
 p=packed.view(torch.uint8).reshape(-1,4)[:,[0,2,1,3]].reshape(k//32,n)
 perm=torch.tensor([i+8*j for i in range(8) for j in range(8)],dtype=torch.long)
 return p.reshape(-1,64)[:,torch.argsort(perm)].reshape(k//32,n).T.contiguous()

def serial(value,depth=0):
 """Bounded metadata serialization; tensor values never copied/printed here."""
 if depth>7:return '<depth-limit>'
 if value is None or isinstance(value,(bool,int,float,str)):return value
 if isinstance(value,enum.Enum):return str(value.value)
 if dataclasses.is_dataclass(value):return {f.name:serial(getattr(value,f.name),depth+1) for f in dataclasses.fields(value) if not f.name.startswith('_')}
 if isinstance(value,dict):return {str(k):serial(v,depth+1) for k,v in value.items()}
 if isinstance(value,(list,tuple)):return [serial(v,depth+1) for v in value]
 if hasattr(value,'shape') and hasattr(value,'dtype'):return {'shape':list(value.shape),'dtype':str(value.dtype),'device':str(value.device)}
 return str(value)

_LIBRARY_HASHES={}

def cuda_library_maps():
 """Only mapped CUDA/JIT shared-library paths/hashes; no other /proc data."""
 result=[];seen=set()
 for line in Path('/proc/self/maps').read_text().splitlines():
  fields=line.split(None,5)
  if len(fields)!=6:continue
  path=fields[5]
  if not path.startswith('/') or '.so' not in Path(path).name:continue
  name=Path(path).name.lower()
  if not any(k in name for k in ('cuda','nvjit','nvrtc','nvidia','cublas','cudnn','nvvm','nvfatbin','nvptx')):continue
  if path in seen:continue
  seen.add(path);row={'path':path}
  try:
   real=Path(path).resolve();stat=real.stat();key=(str(real),stat.st_size,stat.st_mtime_ns)
   if key not in _LIBRARY_HASHES:_LIBRARY_HASHES[key]=sha(real)
   row.update(realpath=str(real),sha256=_LIBRARY_HASHES[key])
  except OSError as e:row['read_error']=type(e).__name__
  result.append(row)
 return sorted(result,key=lambda r:r['path'])
def run(args):
 # All guards precede torch/vLLM imports; no GPU discovery on unapproved cards.
 assert args.run_gpu and args.gpu==0 and os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
 assert os.environ.get('TASK4_RUNTIME') in (None,'0') and not os.environ.get('PYTHONPATH')
 assert not any(k.startswith('TASK3_') for k in os.environ) and not os.environ.get('WORLD_SIZE')
 assert args.output.resolve().is_relative_to(ROOT/'results') and not args.output.exists()
 cachekeys=['TRITON_CACHE_DIR','B12X_COMPILE_CACHE_DIR','VLLM_CACHE_ROOT','TORCHINDUCTOR_CACHE_DIR']
 for key in cachekeys:
  p=Path(os.environ.get(key,'/MISSING')).resolve()
  assert p.is_relative_to(ROOT/'runtime/cache') and p.exists() and not any(p.iterdir()),'Unique initially empty cache required '+key
 busy=subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
 assert not busy,'Physical GPU0 busy; this proposal never signals a process'
 args.output.mkdir(parents=True)
 report={'passed':False,'scope':'GPU0 local E64 native chain; no AG/RS, model attention, service or official score','script_sha256':sha(__file__),'cases':[],'marlin_precision':'W4A16: original MXFP4 weights, BF16 activation/cache/output, FP32 GEMM reduce requested','b12x_precision_qualified':False,'model_accuracy_established':False,'baseline_script_sha256':BASELINE_SCRIPT_SHA256,'gate001_status':'failed during full weight construction; no numeric/timing','minimal_repack_probe002_and003_status':'passed; includes fresh-cache probe003','diagnostic_last_operation':None,'diagnostic_last_sync_ok':None,'loaded_cuda_libraries':{}}
 def emit(stage,**kw):
  row={'stage':stage,**kw}
  with (args.output/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  print(json.dumps(row),flush=True)
 def maps(label):
  rows=cuda_library_maps();report['loaded_cuda_libraries'][label]=rows
  emit('loaded_cuda_libraries',label=label,libraries=rows)
 def operation(label,**fields):
  report['diagnostic_last_operation']={'label':label,**fields}
  emit('operation_begin',label=label,**fields)
 def checkpoint(label,**fields):
  # Startup/first-eager checkpoints never enter captured or timed chains.
  operation('synchronize:'+label,**fields)
  torch.cuda.synchronize()
  report['diagnostic_last_sync_ok']={'label':label,**fields}
  emit('operation_synchronized',label=label,**fields)
 try:
  maps('before_torch_import')
  operation('imports_torch_vllm')
  import torch,vllm
  maps('after_torch_vllm_import')
  S=Path(vllm.__file__).resolve().parent.parent
  for rel,digest in PINS.items():assert sha(S/rel)==digest,'Native source drift '+rel
  from vllm.config import VllmConfig,set_current_vllm_config
  from vllm.forward_context import set_forward_context
  from vllm.v1.worker.workspace import init_workspace_manager,use_workspace_lane,current_workspace_manager
  from vllm.model_executor.layers.fused_moe.activation import MoEActivation
  from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig,FusedMoEParallelConfig,RoutingMethodType,mxfp4_w4a16_moe_quant_config,mxfp4_mxfp8_moe_quant_config
  from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import MoEPrepareAndFinalizeNoDPEPModular
  from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
  from vllm.model_executor.layers.fused_moe.b12x import B12xExperts,_b12x_moe_execution_plan
  from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin
  from vllm.model_executor.layers.quantization.utils.marlin_utils import get_marlin_workspace
  maps('after_full_native_imports')
  operation('torch_cpu_thread_configuration')
  torch.set_num_threads(args.cpu_threads);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
  torch.cuda.set_device(0);dev=torch.device('cuda',0);props=torch.cuda.get_device_properties(dev);assert (props.major,props.minor)==(12,0)
  checkpoint('imports_and_cuda_context_ready')
  maps('after_context_ready')
  report.update(source_pins=PINS,device=props.name,torch_version=torch.__version__,torch_cuda=torch.version.cuda,vllm_version=vllm.__version__,environment={k:v for k,v in os.environ.items() if k.startswith(('B12X_','VLLM_','CUDA_','TRITON_','TORCH_','NVIDIA_TF32_'))},native_binary_sha256={p.name:sha(p) for p in (S/'vllm').glob('*.so') if p.name.startswith(('_C_','_moe_C_'))},driver=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,driver_version','--format=csv,noheader'],text=True).strip())
  config=json.loads((args.model/'config.json').read_text())
  assert config['swiglu_limit']==10. and config['hidden_size']==H and config['moe_intermediate_size']==I and config['n_routed_experts']==G and config['num_experts_per_tok']==K
  index=json.loads((args.model/'model.safetensors.index.json').read_text())['weight_map'];host={k:[] for k in ['w13','w2','s13','s2']};inventory=[]
  for eid in range(args.start_expert,args.start_expert+E):
   parts={}
   for mat in ['w1','w3','w2']:
    parts[mat]={}
    for field in ['weight','scale']:
     key=f'layers.0.ffn.experts.{eid}.{mat}.{field}';raw,sp=raw_tensor(args.model,index,key)
     assert sp['dtype'] in (('I8','U8') if field=='weight' else ('F8_E8M0',)),(key,sp)
     parts[mat][field]=torch.frombuffer(bytearray(raw),dtype=torch.uint8).reshape(sp['shape']).clone()
     inventory.append({'key':key,'shape':sp['shape'],'dtype':sp['dtype'],'sha256':hashlib.sha256(raw).hexdigest()})
   host['w13'].append(torch.cat([parts['w1']['weight'],parts['w3']['weight']],0));host['s13'].append(torch.cat([parts['w1']['scale'],parts['w3']['scale']],0))
   host['w2'].append(parts['w2']['weight']);host['s2'].append(parts['w2']['scale'])
  host={k:torch.stack(x).contiguous() for k,x in host.items()}
  assert host['w13'].shape==(E,2*I,H//2) and host['w2'].shape==(E,H,I//2)
  assert host['s13'].shape==(E,2*I,H//32) and host['s2'].shape==(E,H,I//32)
  assert not bool((host['s13']==255).any() or (host['s2']==255).any())
  hostsha={k:hashlib.sha256(t.numpy().tobytes()).hexdigest() for k,t in host.items()}
  report.update(weights_inventory=inventory,host_shard_sha256=hostsha)
  checkpoint('host_original_weights_loaded')
  operation('global_mapping_full');mapping=torch.full((G,),-1,device=dev,dtype=torch.int32);checkpoint('global_mapping_full_done')
  operation('global_mapping_arange');mapping_values=torch.arange(E,device=dev,dtype=torch.int32);checkpoint('global_mapping_arange_done')
  operation('global_mapping_slice_assignment');mapping[args.start_expert:args.start_expert+E]=mapping_values;checkpoint('global_mapping_ready')
  pc=FusedMoEParallelConfig(tp_size=1,pcp_size=1,dp_size=4,ep_size=4,tp_rank=0,pcp_rank=0,dp_rank=args.start_expert//64,ep_rank=args.start_expert//64,sp_size=1,use_ep=True,all2all_backend='allgather_reducescatter',enable_eplb=False)
  localpc=FusedMoEParallelConfig(tp_size=1,pcp_size=1,dp_size=1,ep_size=1,tp_rank=0,pcp_rank=0,dp_rank=0,ep_rank=0,sp_size=1,use_ep=False,all2all_backend='allgather_reducescatter',enable_eplb=False)
  def mc(name):return FusedMoEConfig(num_experts=E if name=='b12x' else G,num_logical_experts=E if name=='b12x' else G,experts_per_token=K,num_local_experts=E,hidden_dim=H,intermediate_size=I,activation=MoEActivation.SILU,device=dev,routing_method=RoutingMethodType.DeepseekV4,moe_parallel_config=localpc if name=='b12x' else pc,in_dtype=torch.bfloat16,router_logits_dtype=torch.float32,moe_backend=name,swiglu_limit=10.,max_num_tokens=max(args.rows))
  def layer(cfg):
   l=torch.nn.Module();l.moe_config=cfg;l.params_dtype=torch.bfloat16;l.num_experts=E;l.global_num_experts=G;l.layer_name='model.layers.0.ffn.experts';l.activation=MoEActivation.SILU;l.swiglu_limit=10.;l.apply_router_weight_on_input=False;l.expert_map=mapping
   for attr,key in [('w13_weight','w13'),('w2_weight','w2'),('w13_weight_scale','s13'),('w2_weight_scale','s2')]:
    operation('original_weight_gpu_copy',backend=cfg.moe_backend,parameter=attr)
    copied=host[key].to(dev);checkpoint('original_weight_h2d_done',backend=cfg.moe_backend,parameter=attr)
    operation('original_weight_gpu_clone',backend=cfg.moe_backend,parameter=attr)
    l.register_parameter(attr,torch.nn.Parameter(copied.clone(),requires_grad=False));checkpoint('original_weight_clone_done',backend=cfg.moe_backend,parameter=attr)
   return l
  # Source-weight oracle: independently decode original nibble/E8M0, never use
  # backend dequant/repack output or a simplified B12X precision recipe.
  lut=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],dtype=torch.float32)
  def dequant(p,s):return lut[original_nibbles(torch,p).long()]*torch.exp2(s.float()-127.).repeat_interleave(32,dim=1)
  @functools.lru_cache(maxsize=64)
  def expanded(eid):return dequant(host['w13'][eid],host['s13'][eid]),dequant(host['w2'][eid],host['s2'][eid])
  def oracle(x,ids,weights):
   lids=ids.long()-args.start_expert;out=torch.zeros((len(x),H),dtype=torch.float32);clamped=0
   for eid in sorted(set(lids[(lids>=0)&(lids<E)].flatten().tolist())):
    active=(lids==eid).any(1);w,d=expanded(eid);z=x[active].float()@w.T;g,u=z[:,:I],z[:,I:]
    clamped+=int(((g>10)|(u.abs()>10)).sum());inter=torch.nn.functional.silu(g.clamp(max=10))*u.clamp(-10,10)
    out[active]+=(inter@d.T)*(weights*(lids==eid)).sum(1)[active,None]
   return out,clamped
  def metric(a,b):
   x=a.float().flatten();y=b.float().flatten();nx=x.norm();ny=y.norm();zero=bool(ny==0)
   return {'relative_l2':float((x-y).norm()/ny.clamp_min(1e-20)),'cosine':float(torch.dot(x,y)/(nx*ny).clamp_min(1e-20)) if not zero else float(torch.equal(x,y)),'max_abs':float((x-y).abs().max()),'finite':bool(torch.isfinite(x).all()),'reference_zero':zero,'actual_exact_zero':bool(torch.count_nonzero(x)==0)}
  def accepted(m,rel=args.rel,cos=args.cos):return m['finite'] and (m['actual_exact_zero'] if m['reference_zero'] else m['relative_l2']<=rel and m['cosine']>=cos)
  def guard(shape,dtype):
   n=1
   for z in shape:n*=z
   o=torch.full((n+4096,),7,dtype=dtype,device=dev);return o,o[2048:-2048].view(shape)
  def full_invariants(out,ids,kind):
   mask=~((ids>=args.start_expert)&(ids<args.start_expert+E)).any(-1)
   return {'finite_all_rows':bool(torch.isfinite(out).all()),'no_local_rows':int(mask.sum()),'all_no_local_rows_exact_zero':bool(torch.count_nonzero(out[mask])==0),'zero_input_all_rows_exact_zero':bool(torch.count_nonzero(out)==0) if kind=='zero' else None}
  with contextlib.ExitStack() as stack:
   operation('vllm_config_construct');vcfg=VllmConfig();stack.enter_context(set_current_vllm_config(vcfg));checkpoint('vllm_config_ready')
   # Native Marlin lock workspace selection must exist before any expert/kernel.
   operation('native_workspace_manager_init');init_workspace_manager(dev,num_ubatches=1,num_lanes=4);checkpoint('native_workspace_manager_ready')
   engines={};repack_checks=[]
   for lane in (0,1):
    mm=mc('marlin');ml=layer(mm)
    checkpoint('before_native_converter',lane=lane);maps('before_native_converter_lane'+str(lane))
    # Trace pinned native Python statements during startup without replacing code.
    trace_file=str(S/'vllm/model_executor/layers/quantization/utils/marlin_utils_fp4.py')
    trace_names={'prepare_moe_mxfp4_layer_for_marlin','repack_weight','_repack_marlin_experts','permute_scales','mxfp4_marlin_process_scales'}
    native_last={};native_event_count=[0]
    def native_trace(frame,event,arg):
     if frame.f_code.co_filename!=trace_file or frame.f_code.co_name not in trace_names:return None
     if event in ('line','return'):
      native_event_count[0]+=1
      info={'function':frame.f_code.co_name,'line':frame.f_lineno,'event':event,'lane':lane}
      if isinstance(frame.f_locals.get('i'),int):info['expert']=frame.f_locals['i']
      if isinstance(frame.f_locals.get('name'),str):info['projection']=frame.f_locals['name']
      operation('native_converter_statement_boundary',previous=native_last.copy(),current=info)
      torch.cuda.synchronize()
      report['diagnostic_last_sync_ok']={'label':'native_converter_statement_boundary','current':info}
      emit('native_converter_statement_boundary',previous=native_last.copy(),current=info)
      native_last.clear();native_last.update(info)
     return native_trace
    assert sys.gettrace() is None,'Unexpected tracer; do not stack diagnostics'
    sys.settrace(native_trace)
    try:mw1,mw2,ms1,ms2,mb1,mb2=prepare_moe_mxfp4_layer_for_marlin(ml,ml.w13_weight,ml.w2_weight,ml.w13_weight_scale,ml.w2_weight_scale,None,None)
    finally:sys.settrace(None)
    assert native_event_count[0]>0,'Native diagnostic trace did not observe pinned source'
    checkpoint('native_converter_weights_and_scale_conversion_done',lane=lane);maps('after_native_converter_lane'+str(lane))
    assert mb1 is None and mb2 is None
    for eid in range(E):
     for name,packed,sc,n,k,hkey,skey in [('w13',mw1,ms1,2*I,H,'w13','s13'),('w2',mw2,ms2,H,I,'w2','s2')]:
      assert torch.equal(inverse_marlin_weight(torch,packed[eid].cpu(),n,k),original_nibbles(torch,host[hkey][eid])),('Lossy nibble repack',lane,eid,name)
      assert torch.equal(inverse_marlin_scales(torch,sc[eid].cpu(),n,k),host[skey][eid]),('Lossy scale repack',lane,eid,name)
    checkpoint('native_repack_inverse_check_done',lane=lane)
    repack_checks.append({'lane':lane,'all64_experts_all_nibbles_and_scale_bytes_equal':True})
    ml.w13_weight=torch.nn.Parameter(mw1,requires_grad=False);ml.w2_weight=torch.nn.Parameter(mw2,requires_grad=False)
    ml.w13_weight_scale=torch.nn.Parameter(ms1,requires_grad=False);ml.w2_weight_scale=torch.nn.Parameter(ms2,requires_grad=False)
    mq=mxfp4_w4a16_moe_quant_config(ms1,ms2,gemm1_clamp_limit=10.);me=MarlinExperts(mm,mq)
    assert mq.quant_dtype is None and mq.use_mxfp4_w4a16 and me.activation_config.clamp_limit==10.
    checkpoint('native_marlin_experts_constructed',lane=lane)
    bm=mc('b12x');bl=layer(bm);bq=mxfp4_mxfp8_moe_quant_config(bl.w13_weight_scale,bl.w2_weight_scale,gemm1_clamp_limit=10.);be=B12xExperts(bm,bq);be.process_weights_after_loading(bl)
    checkpoint('native_b12x_weights_prepared',lane=lane);maps('after_b12x_weightprepare_lane'+str(lane))
    assert be._quant_mode=='w4a8_mx' and be._w13_layout=='w31' and be.activation_config.clamp_limit==10.
    engines[('marlin',lane)]=(me,MoEPrepareAndFinalizeNoDPEPModular(),ml,lane)
    engines[('b12x',lane)]=(be,MoEPrepareAndFinalizeNoDPEPModular(),bl,2+lane)
   report['repack_checks']=repack_checks;emit('constructed',repack_checks=repack_checks,native_marlin=True,native_b12x_diagnostic=True)
   records=[];first_eager_apply_seen=set()
   for rows in sorted(args.rows,reverse=True):
    for dtype in (torch.int32,torch.int64):
     fixtures=[];plan_metadata=[]
     for lane in (0,1):
      x=torch.empty((rows,H),device=dev,dtype=torch.bfloat16);ids=torch.empty((rows,K),device=dev,dtype=dtype);tw=torch.empty((rows,K),device=dev,dtype=torch.float32);localids=torch.empty((rows,K),device=dev,dtype=torch.int32)
      stream=torch.cuda.Stream();ops={};owners=[]
      for name in ('marlin','b12x'):
       ex,pf,l,slot=engines[(name,lane)];sh=ex.workspace_shapes(rows,I if name=='marlin' else 2*I,H,K,G,E,None,MoEActivation.SILU);ws=[]
       for shape in sh[:2]:o,v=guard(shape,torch.bfloat16);owners.append(o);ws.append(v)
       oo,out=guard((rows,H),torch.bfloat16);fo,fused=guard((rows,H),torch.bfloat16);owners.extend((oo,fo))
       checkpoint('shape_workspace_ready',backend=name,lane=lane,rows=rows,dtype=str(dtype))
       def call(name=name,ex=ex,pf=pf,l=l,slot=slot,ws=ws,fused=fused,out=out,x=x,ids=ids,tw=tw,localids=localids,rows=rows):
        with use_workspace_lane(slot),set_forward_context(None,vcfg,num_tokens=rows):
         routeids,emap,ne=ids,mapping,G
         if name=='b12x':
          localids.copy_(torch.where((ids>=args.start_expert)&(ids<args.start_expert+E),ids-args.start_expert,-1).to(torch.int32));routeids,emap,ne=localids,None,E
         aq,asc,meta,newids,newtw=pf.prepare(x,tw,routeids,ne,emap,False,ex.quant_config,defer_input_quant=ex.expects_unquantized_inputs)
         assert newids is None and newtw is None and aq.data_ptr()==x.data_ptr() and asc is None and aq.dtype==torch.bfloat16
         first=(name,lane) not in first_eager_apply_seen
         if first:
          assert not torch.cuda.is_current_stream_capturing(),'Diagnostics cannot enter a graph'
          checkpoint('before_first_native_apply',backend=name,lane=lane,rows=rows,dtype=str(dtype))
          maps('before_first_apply_'+name+'_lane'+str(lane))
         ex.apply(fused,aq,l.w13_weight,l.w2_weight,tw,routeids,MoEActivation.SILU,ne,emap,None,None,ws[0],ws[1],meta,False)
         if first:
          checkpoint('after_first_native_apply',backend=name,lane=lane,rows=rows,dtype=str(dtype))
          first_eager_apply_seen.add((name,lane))
          maps('after_first_apply_'+name+'_lane'+str(lane))
         pf.finalize(out,fused,tw,routeids,False,ex.finalize_weight_and_reduce_impl())
        return out
       ops[name]={'call':call,'out':out,'fused':fused,'slot':slot}
       if name=='b12x':
        p=_b12x_moe_execution_plan(tokens=rows,topk=K,prepared=ex._prepared(),quant_mode=ex._quant_mode,apply_router_weight_on_input=False,swiglu_limit=10.,swiglu_alpha=1.,swiglu_beta=0.)
        plan_metadata.append({'rows':rows,'dtype':str(dtype),'lane':lane,'native_plan':serial(ex._plans),'execution':serial(p),'quant_mode':ex._quant_mode,'w13_layout':ex._w13_layout,'same_precision_qualified':False})
      fixtures.append({'x':x,'ids':ids,'weights':tw,'ops':ops,'owners':owners,'stream':stream})
     emit('b12x_plan_diagnostic',records=plan_metadata);report.setdefault('b12x_plans',[]).extend(plan_metadata)
     def fill(f,lane,kind,generation):
      gen=torch.Generator(device='cpu').manual_seed(731+rows*3+generation*41+lane*7)
      scale={'global':.25,'owned':.5,'foreign':.5,'skew':1.,'clamp':64.,'zero':0.,'invalid':.25}[kind]
      f['x'].copy_((torch.randn((rows,H),generator=gen)*scale).to(torch.bfloat16))
      rid=torch.rand((rows,G),generator=gen).topk(K,-1).indices
      if kind in ('owned','clamp','zero'):rid=args.start_expert+torch.rand((rows,E),generator=gen).topk(K,-1).indices
      if kind=='foreign':rid=(args.start_expert+E+torch.rand((rows,G-E),generator=gen).topk(K,-1).indices)%G
      if kind=='skew':rid=(args.start_expert+(torch.arange(K)[None,:]+generation*7+lane)%E).expand(rows,-1)
      if kind=='invalid':rid[::2]=-1
      w=torch.rand((rows,K),generator=gen);w/=w.sum(-1,keepdim=True);f['ids'].copy_(rid.to(dtype));f['weights'].copy_(w)
     lock_ptrs=[]
     for lane,f in enumerate(fixtures):
      fill(f,lane,'global',0);torch.cuda.synchronize()
      with torch.cuda.stream(f['stream']):
       with use_workspace_lane(lane):lock_ptrs.append(get_marlin_workspace(dev).data_ptr())
       for _ in range(3):
        for op in f['ops'].values():op['call']()
      f['stream'].synchronize()
      for op in f['ops'].values():
       graph=torch.cuda.CUDAGraph()
       with torch.cuda.graph(graph,stream=f['stream']):op['call']()
       op['graph']=graph
     assert len(set(lock_ptrs))==2,'Two lanes unexpectedly share Marlin locks'
     emit('capture',rows=rows,dtype=str(dtype),marlin_lock_pointers=lock_ptrs,independent_scratch=True)
     for kind in ['global','owned','foreign','skew','clamp','zero','invalid']:
      for generation in (0,1):
       for lane,f in enumerate(fixtures):fill(f,lane,kind,generation)
       torch.cuda.synchronize();before=[[t.clone() for t in (f['x'],f['ids'],f['weights'])] for f in fixtures]
       # Poison the actual destinations outside captured/timed chains. Exactzero
       # assertions therefore cannot pass merely by retaining a prior zero.
       for f in fixtures:
        for op in f['ops'].values():op['out'].fill_(float('nan'));op['fused'].fill_(float('nan'))
       torch.cuda.synchronize()
       for f in fixtures:
        with torch.cuda.stream(f['stream']):
         for op in f['ops'].values():op['call']()
       torch.cuda.synchronize();eager=[{name:op['out'].clone() for name,op in f['ops'].items()} for f in fixtures]
       eager_invariants=[{name:full_invariants(y,f['ids'],kind) for name,y in ys.items()} for f,ys in zip(fixtures,eager)]
       for f in fixtures:
        for op in f['ops'].values():op['out'].fill_(float('nan'));op['fused'].fill_(float('nan'))
       torch.cuda.synchronize()
       for f in fixtures:
        with torch.cuda.stream(f['stream']):
         for op in f['ops'].values():op['graph'].replay()
       torch.cuda.synchronize()
       for lane,f in enumerate(fixtures):
        assert all(torch.equal(t,b) for t,b in zip((f['x'],f['ids'],f['weights']),before[lane])),'Input mutation'
        assert all(bool((o[:2048]==7).all()) and bool((o[-2048:]==7).all()) for o in f['owners']),'Guard corruption'
        graph_inv={name:full_invariants(op['out'],f['ids'],kind) for name,op in f['ops'].items()}
        ge={name:metric(op['out'],eager[lane][name]) for name,op in f['ops'].items()}
        ok_inv=all(z['finite_all_rows'] and z['all_no_local_rows_exact_zero'] and z['zero_input_all_rows_exact_zero'] is not False for invs in (graph_inv,eager_invariants[lane]) for z in invs.values())
        ok_ge=all(accepted(z,rel=.03,cos=.999) for z in ge.values())
        active=torch.nonzero(((f['ids']>=args.start_expert)&(f['ids']<args.start_expert+E)).any(1)).flatten()[:args.oracle_rows]
        if len(active)==0:active=torch.arange(min(args.oracle_rows,rows),device=dev)
        ref,clamped=oracle(f['x'][active].cpu(),f['ids'][active].cpu(),f['weights'][active].cpu())
        sc={name:metric(op['out'][active].cpu(),ref) for name,op in f['ops'].items()}
        row={'rows':rows,'dtype':str(dtype),'lane':lane,'distribution':kind,'generation':generation,'eager_invariants':eager_invariants[lane],'graph_invariants':graph_inv,'graph_eager':ge,'source_fp32_screen':sc,'marlin_fp32_screen_pass':accepted(sc['marlin']),'b12x_fp32_diagnostic_only':True,'b12x_same_precision_qualified':False,'cross_backend_diagnostic':metric(f['ops']['marlin']['out'],f['ops']['b12x']['out']),'oracle_rows':active.cpu().tolist(),'clamped_values':clamped,'passed':ok_inv and ok_ge and accepted(sc['marlin'])}
        with (args.output/'records.jsonl').open('a') as fobj:fobj.write(json.dumps(row)+'\n')
        records.append(row);emit('numeric',rows=rows,dtype=str(dtype),lane=lane,distribution=kind,generation=generation,passed=row['passed'])
        assert row['passed'],('Local Marlin source-FP32 screen/invariants failed',row)
        if kind=='clamp':assert clamped>0,'Clamp fixture never activated clamp'
     def timing(name):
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
     torch.cuda.synchronize();t1={n:timing(n) for n in ['b12x','marlin']};t2={n:timing(n) for n in ['marlin','b12x']}
     rec={'rows':rows,'dtype':str(dtype),'first':t1,'reverse':t2,'marlin_speedup':statistics.mean([t1['b12x']['median_ms'],t2['b12x']['median_ms']])/statistics.mean([t1['marlin']['median_ms'],t2['marlin']['median_ms']]),'scope':'twoLaneLocalNativeChainOnlyNoAGRS; not tuned serving baseline'}
     report.setdefault('timings',[]).append(rec);emit('timing',**rec)
     torch.cuda.synchronize()
   assert all(hashlib.sha256(t.numpy().tobytes()).hexdigest()==hostsha[k] for k,t in host.items())
   report.update(passed=True,cases=records,independent_source_fp4_fp32_screen=True,exact_same_precision_oracle=False,model_or_collective_qualified=False,formal_benchmark=False)
   emit('complete',passed=True,formal_benchmark=False,b12x_precision_qualified=False)
 except BaseException as exc:
  report.update(error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
  try:maps('failure_loaded_libraries')
  except BaseException as maps_error:report['library_maps_error']=type(maps_error).__name__
  emit('failure',error_type=type(exc).__name__,error=str(exc),last_operation=report.get('diagnostic_last_operation'),last_sync_ok=report.get('diagnostic_last_sync_ok'))
  raise
 finally:(args.output/'summary.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-gpu',action='store_true');p.add_argument('--gpu',type=int,choices=[0],required=True);p.add_argument('--model',type=Path,default=Path('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731'));p.add_argument('--output',type=Path,required=True);p.add_argument('--start-expert',type=int,choices=[0,64,128,192],default=0);p.add_argument('--rows',type=int,nargs='+',default=[160,320]);p.add_argument('--cpu-threads',type=int,default=4);p.add_argument('--oracle-rows',type=int,default=2);p.add_argument('--rounds',type=int,default=5);p.add_argument('--iterations',type=int,default=10);p.add_argument('--rel',type=float,default=.06);p.add_argument('--cos',type=float,default=.998)
 a=p.parse_args();assert 0<a.rel<=.06 and a.cos>=.998
 assert a.rows and all(x in (160,320) for x in a.rows) and a.rounds>=3 and a.iterations>0 and 1<=a.oracle_rows<=4
 run(a)
