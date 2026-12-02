#!/usr/bin/env python3
"""UNRUN: native Humming grouped four-math-warp schedule, one-field candidate.
No AG/RS, model service, synthetic benchmark, weight download or shared-venv edit.
"""
from pathlib import Path
import argparse,contextlib,copy,dataclasses,functools,hashlib,json,os,statistics,struct,subprocess,time,traceback
H,I,E,G,K=4096,2048,64,256,6
ROOT=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
ARMS=('native_8warp','candidate_4warp_n256')
PINS={'vllm/model_executor/layers/fused_moe/oracle/mxfp4.py': 'c78e59c30c6cd9e61c3504e185e600193349cb3cd72315c76375def9994214a6', 'vllm/model_executor/layers/quantization/utils/humming/moe.py': '2ba704b9cf61ab4b0f9b0b3c68494f9c23470cd8c5e1e5859a507c45df12bbe2', 'vllm/model_executor/layers/quantization/utils/humming/linear.py': '1cc9ef8170b9110486d5783f8c7f658b78d490aad7cdedf3edfe16e4ac24a86d', 'vllm/model_executor/layers/quantization/utils/humming/activation.py': 'd4dce893f13ec2edb6ef6b8cf15f4bcb1ed2f5f870feeaa32250fc4c7dcf05f9', 'vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py': '411d19be9975f6311ed3bd1ae7f76572fcd1f4cb42c1ece9daad4bb224f336c8', 'vllm/model_executor/layers/fused_moe/prepare_finalize/no_dp_ep.py': '1f3c0bc71e01209690e787c52554eb358ae56eb78b730a9572ba047f8ba2593b', 'vllm/model_executor/layers/fused_moe/moe_permute_unpermute.py': 'de4992019d88ef8fa1f162ac55466b0fc8137eecc8fc59292eb282c3af5f167f', 'vllm/model_executor/layers/fused_moe/modular_kernel.py': '0692f353e2ba6596c1d4abbad549b533e6838d0f8153b186686a9514c98b9b0a', 'vllm/model_executor/layers/fused_moe/config.py': '2c2c837ebcca94d3d0bbb366a6b3b025bb0fc5a2ca8e4c10e04d303b42fc88b6', 'vllm/v1/worker/workspace.py': '94f300f4999e7f1872f33cabeb22ccc1276323273d34b6771f0aa284c65c5233', 'humming/config/config.py': '00eceae9c35e0402b33a214c24ace7f3079a519f91161332faa3e83fba1297ae', 'humming/config/mma.py': '426a3a55008f16dff8890650e4961d5571f37941c0b56be511507c1f47b500b6', 'humming/tune/sm120.py': '6433bbd30f730b52b40b724e86b01f8a085bdc05c79151e331908ee04b36dbc0', 'humming/tune/base.py': 'a83dddabf93c5dca8d2f4d0d576b49b5a9c43313fbda78d6011f730e1a6b607f', 'humming/tune/__init__.py': 'a4ce78b93fb237dc978150b9c74c25cc5895cdd9561a09b94f4fe71ac44719b1', 'humming/forward.py': '0bacc502c43919cc573505f507af699f33db700f1029c4668fb1c26df9544b36', 'humming/ops/gemm.py': '98150b7115587259fc02463e35ad89e5dd520d74452636ea2e1b08e8ef30a6e1', 'humming/kernel/humming.py': 'fcb8e8c78cc91ef304a85dc7d529959ac0fc8fd35f5166b45981fa32de0c74a6', 'humming/kernel/process_input.py': 'bcc24dd9113b3ec912e7e2f52c4e03f5eda1ac3fa9654e111d53bb088ebfc912', 'humming/ops/input.py': '004c8cbcdd46d9335e6499fd1498d8d520c9e29b441f332347ff5304c15de937', 'humming/tune/process_input.py': '466c44fed11fd4c42cc66626d2803815175cc1d0b6b12504ad38398c9e540230', 'humming/include/humming/kernel/process_input/quantization.cuh': '42c48fa3b7497f66a93947f6d281433eac14d5cda6dc4dd6698ba7c9bb3ed0e4', 'humming/include/humming/kernel/process_input.cuh': '244f4bf777170fa5887e6a37f4d5b36397a5c1b632aae428637e7faab5e2a85b', 'humming/include/humming/scheduler.cuh': '7dc0223cb2c2237166ace9d91665ce58c635137699a2c5b9605a101109a3204b', 'humming/include/humming/epilogue/pipeline.cuh': 'ff293e2d9401769e7acad74331b573bff8e98bb190092956652ae634e53fed48', 'humming/include/humming/epilogue/gmem_writer.cuh': '429cb068e24d1106a4e59a420f29bd61491353d0bd5eb64132c4b8da4e9710df', 'humming/include/humming/kernel/humming_ws.cuh': '70b88113671d993fad05643b60380ad95f3965d5e91ee10319efd0904baf18c6', 'humming/include/humming/kernel/humming.cuh': 'cc024555ace2453d237f90effea884bb4d52ce1f331d22a37117a52bf673563d', 'humming/jit/compiler.py': '189f0b71c6c62f4017cba4454c306ff5c4c286e294c46d72d9c0cf1457783b40', 'humming/jit/runtime.py': '98890a69b95ad6ce0cf2be79f69149edc280e6956eb37235578713cbe6c74257', 'humming/csrc/launcher/launcher.cpp': 'f770b473715a6f5389fb77c6e3a17390357a2df162558512d363d2afc1a29eae', 'humming/ops/launcher.py': 'bc2d3fb62a9d08ea83ef9192fc56d2e145a2698364c4d423376e68f5377396cb', 'humming/ops/utils.py': 'f40116b995c7c2bb20b5ee1293964d62d4d919b2205a13efb92093c3168a7ec7', 'humming/include/humming/kernel/process_input/activation.cuh': 'a52a32bf45c8e1de80d3a052944eff05219ae29dcf105309ce95e179bb905996', 'humming/include/humming/kernel/process_input/context.cuh': '5e190eb0362812515d630038ab369578b08824db0fd136c0bd6b1889e26dddec', 'humming/device.py': '76157b39ef2cdfa12eb3146023d8a7753d7a68d3a5eb8ac14f6f46db3a7aabb1', 'humming/tune/candidate.py': 'fe32cc32b3c5d02a9f8407db5c58f8c930ebcefe293d3d96f575cabb0f9e212b', 'humming/utils/smem.py': '77949ca1b9cc618b2f8da7291bf0d4ea0be95d963f7a27e2e8f66e45ae71c00c'}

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

def preflight(args):
 assert args.run_gpu and args.gpu==0
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0','Only physical GPU0 is allowed'
 assert os.environ.get('TASK4_RUNTIME') in (None,'0')
 assert not os.environ.get('PYTHONPATH') and not os.environ.get('WORLD_SIZE')
 forbidden=[k for k in os.environ if k.startswith(('TASK3_','SYN_HUMMING_','B12X_'))]
 assert not forbidden,('Injected service/backend environment',forbidden)
 allowed_humming={'HUMMING_CACHE_DIR','HUMMING_TMP_DIR'}
 assert not [k for k in os.environ if k.startswith('HUMMING_') and k not in allowed_humming]
 assert not [k for k in os.environ if k.startswith('VLLM_HUMMING_')]
 assert os.environ.get('VLLM_BATCH_INVARIANT') in (None,'0')
 assert os.environ.get('NVIDIA_TF32_OVERRIDE') in (None,'0')
 caches={}
 for key in ('HUMMING_CACHE_DIR','HUMMING_TMP_DIR','TRITON_CACHE_DIR','VLLM_CACHE_ROOT','TORCH_EXTENSIONS_DIR','CUDA_CACHE_PATH'):
  val=os.environ.get(key);assert val,'Explicit isolated cache required '+key
  p=Path(val).resolve();assert p.is_relative_to(ROOT/'runtime/cache'),('Cache outside workroot',key)
  assert not p.exists() or (p.is_dir() and not any(p.iterdir())),('Cache must be nonexistent or empty',key,str(p))
  caches[key]=str(p)
 assert len(set(caches.values()))==len(caches),'Each cache needs its own directory'
 assert args.output.resolve().is_relative_to(ROOT/'results') and not args.output.exists()
 assert args.model.resolve()==Path('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731').resolve()
 busy=subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
 assert not busy,'GPU0 busy; proposal never stops or signals processes'
 return caches

def select_interval(table, shape_m):
 """Mirror native launcher's strictly-open-lower/closed-upper dispatch."""
 hits=[(i,e) for i,e in enumerate(table) if e[0]<shape_m<=(e[1] if e[1]>0 else 1<<30)]
 assert len(hits)==1,('Expected exactly one native interval',shape_m,hits)
 return hits[0]

def patch_short_interval(table, actual_valid, arm):
 assert arm in ARMS
 native=copy.deepcopy(table);patched=copy.deepcopy(table)
 target_idx,target=select_interval(native,actual_valid)
 metadata_idx,metadata=select_interval(native,1)
 base=target[2]
 assert tuple(base['block_shape'])==(16,256,64),'Native short tile changed; review instead of guessing'
 assert tuple(base['warp_shape'])==(16,32,64),'Expected current eight-math-warp native schedule'
 assert base.get('use_stream_k') is True and base.get('use_warp_spec') is True
 assert base.get('num_ctas_per_sm')==1 and base.get('num_stages')==4
 if arm=='candidate_4warp_n256':patched[target_idx][2]['warp_shape']=[16,64,64]
 diffs=[]
 for idx,(a,b) in enumerate(zip(native,patched,strict=True)):
  assert a[:2]==b[:2]
  for key in set(a[2])|set(b[2]):
   if a[2].get(key)!=b[2].get(key):diffs.append([idx,key,a[2].get(key),b[2].get(key)])
 expected=[[target_idx,'warp_shape',base['warp_shape'],[16,64,64]]] if arm=='candidate_4warp_n256' else []
 assert diffs==expected,('Unexpected table mutation',diffs,expected)
 assert select_interval(patched,1)[0]==metadata_idx and select_interval(patched,actual_valid)[0]==target_idx
 return patched,{'metadata_probe_shape_m':1,'metadata_probe_index':metadata_idx,
                 'metadata_probe_interval':metadata[:2],'target_index':target_idx,
                 'target_interval':target[:2],'actual_valid_shape_m':actual_valid,'table_diffs':diffs,
                 'candidate_axis':'warp-N 32 to 64, eight to four math warps; fixed block-N256'}

def table_selftest():
 base={'use_stream_k':True,'use_warp_spec':True,'num_ctas_per_sm':1,'num_stages':4,'block_shape':[16,256,64],'warp_shape':[16,32,64]}
 native=[[0,4,copy.deepcopy(base)],[4,512,copy.deepcopy(base)],[512,1024,copy.deepcopy(base)],[1024,1<<30,copy.deepcopy(base)]]
 frozen=copy.deepcopy(native)
 for valid in (240,480):
  for arm in ARMS:
   got,meta=patch_short_interval(native,valid,arm)
   assert len(got)==len(native) and select_interval(got,1)[0]==0 and meta['target_index']==1
   assert select_interval(got,960)[0]==2 and select_interval(got,1920)[0]==3
   assert got[0]==native[0] and got[2:]==native[2:] and native==frozen
   b,w=got[1][2]['block_shape'],got[1][2]['warp_shape']
   math_warps=(b[0]//w[0])*(b[1]//w[1])*(b[2]//w[2])
   assert math_warps==(4 if arm=='candidate_4warp_n256' else 8)
 return {'passed':True,'covers_metadata_probe1_and_valid_targets':True,'full_table_preserved':True,'only_warp_shape_changes':True}

def run(args):
 caches=preflight(args);args.output.mkdir(parents=True)
 report={'passed':False,'scope':'singleGPU-E64-nativeHumming-localChainOnly-noAGRS-noModel-noFormalBench',
         'script_sha256':sha(__file__),'gpu':0,'caches':caches,'records':[],'timings':[],'selected_configs':[],
         'full_model_accuracy_established':False,'formal_throughput_established':False,'cpu_table_selftest':table_selftest(),
         'prior_gate':'streamk-local-gate-002 passed 112 cases; ~0.8-1% two-lane effect, preserved',
         'candidate_scope':'one selected native short interval; warp_shape only; no stream-K or precision change'}
 stack=contextlib.ExitStack()
 def emit(stage,**kw):
  row={'stage':stage,**kw}
  with (args.output/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  print(json.dumps(row),flush=True)
 try:
  # No native imports occur until physical-GPU, empty-cache and process guards pass.
  import torch
  torch.set_num_threads(args.cpu_threads);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
  torch.manual_seed(731)
  report['cpu_recipe_selftest']=cpu_recipe_selftest(torch)
  assert not torch.cuda.is_initialized(),'CPU selfcheck must not initialize CUDA'
  import vllm
  site=Path(vllm.__file__).resolve().parent.parent
  for rel,digest in PINS.items():assert sha(site/rel)==digest,'Native source drift '+rel
  from vllm.config import VllmConfig,set_current_vllm_config
  from vllm.forward_context import set_forward_context
  from vllm.v1.worker.workspace import init_workspace_manager,use_workspace_lane
  from vllm.model_executor.layers.fused_moe.activation import MoEActivation
  from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig,FusedMoEParallelConfig,RoutingMethodType
  from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import MoEPrepareAndFinalizeNoDPEPModular
  from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingGroupedExperts
  from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend,convert_weight_to_mxfp4_moe_kernel_format,make_mxfp4_moe_quant_config,select_deepseek_v4_mxfp4_moe_backend
  from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
  from humming.kernel.humming import HummingKernel
  import humming
  from humming.device import current_device
  from humming.config import GemmType
  from humming.tune.candidate import DeviceProfile,TuningProblem,ScheduleCandidate,analyze_candidate
  report['native_binary_hashes']={str(p.relative_to(site)):sha(p) for folder in ('humming','vllm') for p in (site/folder).glob('*.so')}
  torch.cuda.set_device(0);dev=torch.device('cuda',0);props=torch.cuda.get_device_properties(dev)
  assert (props.major,props.minor)==(12,0)
  vcfg=VllmConfig();stack.enter_context(set_current_vllm_config(vcfg))
  init_workspace_manager(dev,num_ubatches=1,num_lanes=4)
  cfg=json.loads((args.model/'config.json').read_text())
  assert (cfg['hidden_size'],cfg['moe_intermediate_size'],cfg['n_routed_experts'],cfg['num_experts_per_tok'],cfg['swiglu_limit'])==(H,I,G,K,10.)
  index=json.loads((args.model/'model.safetensors.index.json').read_text())['weight_map']
  host={k:[] for k in ('w13','w2','s13','s2')};inventory=[]
  for eid in range(args.start_expert,args.start_expert+E):
   mats={}
   for mat in ('w1','w3','w2'):
    mats[mat]={}
    for field in ('weight','scale'):
     key=f'layers.0.ffn.experts.{eid}.{mat}.{field}';raw,sp=raw_tensor(args.model,index,key)
     assert sp['dtype'] in (('I8','U8') if field=='weight' else ('F8_E8M0',))
     mats[mat][field]=torch.frombuffer(bytearray(raw),dtype=torch.uint8).reshape(sp['shape']).clone()
     inventory.append({'key':key,'shape':sp['shape'],'dtype':sp['dtype'],'sha256':hashlib.sha256(raw).hexdigest()})
   host['w13'].append(torch.cat([mats['w1']['weight'],mats['w3']['weight']],0))
   host['s13'].append(torch.cat([mats['w1']['scale'],mats['w3']['scale']],0))
   host['w2'].append(mats['w2']['weight']);host['s2'].append(mats['w2']['scale'])
  host={k:torch.stack(v).contiguous() for k,v in host.items()}
  assert host['w13'].shape==(E,2*I,H//2) and host['w2'].shape==(E,H,I//2)
  assert host['s13'].shape==(E,2*I,H//32) and host['s2'].shape==(E,H,I//32)
  assert not bool((host['s13']==255).any() or (host['s2']==255).any())
  hostsha={k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in host.items()}
  mapping=torch.full((G,),-1,dtype=torch.int32,device=dev)
  mapping[args.start_expert:args.start_expert+E]=torch.arange(E,dtype=torch.int32,device=dev)
  pc=FusedMoEParallelConfig(tp_size=1,pcp_size=1,dp_size=4,ep_size=4,tp_rank=0,pcp_rank=0,dp_rank=args.start_expert//E,ep_rank=args.start_expert//E,sp_size=1,use_ep=True,all2all_backend='allgather_reducescatter',enable_eplb=False)
  moe=FusedMoEConfig(num_experts=G,num_logical_experts=G,experts_per_token=K,num_local_experts=E,hidden_dim=H,intermediate_size=I,activation=MoEActivation.SILU,device=dev,routing_method=RoutingMethodType.DeepseekV4,moe_parallel_config=pc,in_dtype=torch.bfloat16,router_logits_dtype=torch.float32,moe_backend='humming',swiglu_limit=10.,max_num_tokens=max(args.rows))
  # One canonical original checkpoint copy, converted once. All arms and lanes
  # share these read-only prepared weight Parameter objects; no clone per lane.
  layer=torch.nn.Module();layer.moe_config=moe;layer.params_dtype=torch.bfloat16;layer.num_experts=E;layer.global_num_experts=G;layer.layer_name='model.layers.0.ffn.experts';layer.activation=MoEActivation.SILU;layer.swiglu_limit=10.;layer.apply_router_weight_on_input=False;layer.expert_map=mapping
  for attr,key in [('w13_weight','w13'),('w2_weight','w2'),('w13_weight_scale','s13'),('w2_weight_scale','s2')]:layer.register_parameter(attr,torch.nn.Parameter(host[key].to(dev),requires_grad=False))
  backend,selected=select_deepseek_v4_mxfp4_moe_backend(moe)
  assert backend==Mxfp4MoeBackend.HUMMING and selected is HummingGroupedExperts
  convert_weight_to_mxfp4_moe_kernel_format(backend,layer,layer.w13_weight,layer.w2_weight,layer.w13_weight_scale,layer.w2_weight_scale,activation=MoEActivation.SILU,activation_key=kMxfp8Dynamic)
  for part,c in layer.humming_configs.items():
   assert (c.a_dtype.num_bits,c.b_dtype.num_bits,c.input_scale_group_size,c.weight_scale_group_size)==(8,4,32,32)
   assert not c.use_fused_e8m0_scale and not c.use_packed_k_layout and not c.pad_shape_n and not c.pad_shape_k
  def tensor_digest(t):return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
  prepared_params={name:p for name,p in layer.named_parameters()}
  assert all(n in prepared_params for n in ('w13_weight','w2_weight','w13_weight_scale','w2_weight_scale'))
  prepared_sha={name:tensor_digest(p) for name,p in prepared_params.items()}
  report.update(source_pins=PINS,weights_inventory=inventory,host_shard_sha256=hostsha,prepared_shard_sha256=prepared_sha,
                humming_config={k:str(v) for k,v in layer.humming_configs.items()},
                software={'torch':torch.__version__,'torch_cuda':torch.version.cuda,'vllm':vllm.__version__,'humming':getattr(humming,'__version__',None)},
                device={'name':props.name,'sm_count':props.multi_processor_count,'total_memory':props.total_memory},
                shared_weight_parameter_objects=True,independent_locks_and_scratch=True,
                prepared_storage={name:{'object_id':id(p),'data_ptr':p.data_ptr(),'shape':list(p.shape),'dtype':str(p.dtype)} for name,p in prepared_params.items()})
  report['nvidia_smi']=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=index,uuid,name,driver_version','--format=csv,noheader'],text=True).strip()
  def fresh_engine(rows,arm,lane):
   q=make_mxfp4_moe_quant_config(backend,layer.w13_weight_scale,layer.w2_weight_scale,swiglu_limit=10.,layer=layer)
   ex=HummingGroupedExperts(moe,q)
   assert q.w1_scale.data_ptr()==layer.w13_weight_scale.data_ptr() and q.w2_scale.data_ptr()==layer.w2_weight_scale.data_ptr(),'Prepared scale storage must be shared'
   assert ex.expects_unquantized_inputs and ex.activation_config.clamp_limit==10.
   assert not ex.compute_config.get('use_f16_accum') and not ex.compute_config.get('use_batch_invariant')
   # Obtain the target by the SAME native helper and forward context used by
   # apply; do not use a guessed 240/480 bucket as an independent dispatch key.
   probe_ids=torch.empty((rows,K),dtype=torch.int32,device=dev)
   with set_forward_context(None,vcfg,num_tokens=rows):
    actual_global=ex.get_global_valid_shape_m(probe_ids)
    valid=ex.estimate_local_valid_shape_m(probe_ids)
   chosen={}
   for part,attr in [('w13','w13_tuning_config'),('w2','w2_tuning_config')]:
    native=copy.deepcopy(getattr(ex,attr))
    table,selection=patch_short_interval(native,valid,arm)
    setattr(ex,attr,table);setattr(ex,attr+'_str',json.dumps(table))
    # Native CPU resource/geometry model, then actual native compile below.
    # ScheduleCandidate deliberately has a smaller schema than TuningConfig;
    # num_sms/use_pdl are retained in the real table but excluded from this model.
    fields={f.name for f in dataclasses.fields(ScheduleCandidate) if not f.name.startswith('_') and f.name!='candidate_id'}
    target=table[selection['target_index']][2]
    assert target.get('output_chunk_rows',0)==0,'Nonzero output chunk changes native resource contract'
    assert set(target)-fields<=set(('num_sms','use_pdl','evict_weights_first','output_chunk_rows')),('Unmodeled native tactic fields changed',sorted(set(target)-fields))
    schedule_config={k:(tuple(v) if k in ('block_shape','warp_shape') else v) for k,v in target.items() if k in fields}
    candidate=ScheduleCandidate.from_config(f'{arm}-{part}',schedule_config)
    device_profile=DeviceProfile(name=current_device.name,sm_version=current_device.sm_version,num_sms=current_device.sm_count,
                  max_smem_size=current_device.max_smem_size,max_smem_per_sm=current_device.max_smem_size,
                  max_threads_per_sm=current_device.max_threads_per_sm,max_registers_per_sm=current_device.max_registers_per_sm)
    problem=TuningProblem(layer_config=layer.humming_configs[part],shape_m=valid,gemm_type=GemmType.GROUPED_CONTIGUOUS,
                         device=device_profile,use_f16_accum=False,use_batch_invariant=False,use_m_major_input_scale=False)
    analysis=analyze_candidate(problem,candidate)
    resource={'hard_violations':list(analysis.hard_violations),'resource_violations':list(analysis.resource_violations),
              'num_math_threads':analysis.num_math_threads,'num_load_threads':analysis.num_load_threads,
              'num_threads':analysis.num_threads,'smem_size':analysis.smem_size,'thread_smem_cta_limit':analysis.thread_smem_cta_limit,
              'waves':analysis.waves,'num_output_tiles':analysis.num_output_tiles,'legal':analysis.legal,
              'model_excluded_fields':sorted(set(target)-fields),'conservative_smem_per_sm':current_device.max_smem_size}
    emit('native_legality',rows=rows,arm=arm,lane=lane,part=part,analysis=resource)
    assert analysis.legal,('Native candidate/resource rejection',resource)
    assert analysis.num_math_threads==(128 if arm=='candidate_4warp_n256' else 256)
    assert analysis.num_threads==(256 if arm=='candidate_4warp_n256' else 384) and analysis.num_load_threads==128
    prepared=HummingKernel.prepare_kernels(layer.humming_configs[part].to_str(),ex.compute_config_str,getattr(ex,attr+'_str'),device=dev)
    specs=prepared.reshape(-1,4).tolist();assert len(specs)==len(table)
    for spec,entry in zip(specs,table,strict=True):assert spec[:2]==entry[:2]
    target_idx=selection['target_index'];probe_idx=selection['metadata_probe_index']
    kernel=HummingKernel._id2kernel[specs[target_idx][2]];kernel.assert_smem_size_matches_estimate()
    probe_kernel=HummingKernel._id2kernel[specs[probe_idx][2]]
    assert bool(kernel.use_stream_k) is True and bool(kernel.use_warp_spec) is True
    assert kernel.num_math_threads==(128 if arm=='candidate_4warp_n256' else 256)
    assert kernel.num_threads==(256 if arm=='candidate_4warp_n256' else 384)
    assert tuple(kernel.block_shape)==(16,256,64) and tuple(kernel.warp_shape)==tuple(target['warp_shape'])
    path=Path(kernel.kernel_filename);files={}
    for name in ('kernel.cu','kernel.cubin','cmdline.json','signature.txt','stderr.log'):
     p=path.parent/name
     if p.exists():files[name]={'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)}
    chosen[part]={'native_selection':selection,'native_global_valid_rows':actual_global,'native_legality_analysis':resource,
                  'native_config':native[target_idx][2],'selected_config':table[target_idx][2],
                  'native_table':native,'selected_table':table,'compiled_dispatch_table':specs,
                  'native_table_sha256':hashlib.sha256(json.dumps(native,sort_keys=True).encode()).hexdigest(),
                  'selected_table_sha256':hashlib.sha256(json.dumps(table,sort_keys=True).encode()).hexdigest(),
                  'metadata_probe_kernel_id':probe_kernel.kernel_id,'metadata_probe_kernel_name':probe_kernel.kernel_name,
                  'kernel_id':kernel.kernel_id,'kernel_name':kernel.kernel_name,'kernel_filename':str(path),
                  'compiled_num_threads':kernel.num_threads,'compiled_num_math_threads':kernel.num_math_threads,
                  'compiled_num_load_threads':kernel.num_load_threads,'compiled_producer_registers':kernel.producer_registers,
                  'compiled_consumer_registers':kernel.consumer_registers,'compiled_warp_shape':list(kernel.warp_shape),
                  'estimated_smem_bytes':kernel.estimated_smem_size,'compiled_files':files}
   report['selected_configs'].append({'rows':rows,'arm':arm,'lane':lane,'selected':chosen})
   emit('selected_config',rows=rows,arm=arm,lane=lane,selected=chosen)
   return ex,MoEPrepareAndFinalizeNoDPEPModular(),chosen
  def guard(shape,dtype):
   n=1
   for z in shape:n*=z
   owner=torch.full((n+4096,),7,dtype=dtype,device=dev)
   return owner,owner[2048:-2048].view(shape)
  def metric(a,b):
   x=a.float().flatten();y=b.float().flatten();nx=x.norm();ny=y.norm();zero=bool(ny==0)
   return {'relative_l2':float((x-y).norm()/ny.clamp_min(1e-20)),'cosine':float(torch.dot(x,y)/(nx*ny).clamp_min(1e-20)) if not zero else float(torch.equal(x,y)),
           'max_abs':float((x-y).abs().max()),'finite':bool(torch.isfinite(x).all()),'ref_norm':float(ny),'reference_zero':zero,'actual_exact_zero':bool(torch.count_nonzero(x)==0)}
  def pass_metric(m):return m['finite'] and (m['actual_exact_zero'] if m['reference_zero'] else m['relative_l2']<=args.rel and m['cosine']>=args.cos)
  lut=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],dtype=torch.float32)
  def dequant(p,s):
   nib=torch.stack([p&15,p>>4],-1).reshape(p.shape[0],p.shape[1]*2).long()
   return lut[nib]*torch.exp2(s.float()-127.).repeat_interleave(32,1)
  @functools.lru_cache(maxsize=64)
  def expanded(eid):return dequant(host['w13'][eid],host['s13'][eid]),dequant(host['w2'][eid],host['s2'][eid])
  def oracle(x,ids,weights,quantized):
   # Independent source FP4 decode + CPU FP32 matmuls. Humming precision:
   # K32 A1 QDQ -> FC1 BF16 -> FP32 clamp/silu -> K32 A2 QDQ
   # -> FC2 BF16 -> FP32 route sum -> BF16 output. Stream-K may round
   # partials/alter reduction order: this is an independent tolerance oracle,
   # not a bitwise emulation of its internal partial reductions. FP32 retained.
   lids=ids.long()-args.start_expert;out=torch.zeros((len(x),H),dtype=torch.float32);clamped=0
   xq=cpu_mxfp8_qdq(torch,x,'humming') if quantized else x.float()
   for eid in sorted(set(lids[(lids>=0)&(lids<E)].flatten().tolist())):
    active=(lids==eid).any(1);w,d=expanded(eid);z=xq[active]@w.T
    if quantized:z=z.to(torch.bfloat16).float()
    gate,up=z[:,:I],z[:,I:];clamped+=int(((gate>10)|(up.abs()>10)).sum())
    inter=torch.nn.functional.silu(gate.clamp(max=10))*up.clamp(-10,10)
    if quantized:inter=cpu_mxfp8_qdq(torch,inter,'humming')
    down=inter@d.T
    if quantized:down=down.to(torch.bfloat16).float()
    out[active]+=down*(weights*(lids==eid)).sum(1)[active,None]
   return out.to(torch.bfloat16).float() if quantized else out,clamped
  def whole_output_checks(out,f,kind):
   assert bool(torch.isfinite(out).all()),'Nonfinite full output'
   no_local=~((f['ids']>=args.start_expert)&(f['ids']<args.start_expert+E)).any(-1)
   assert bool(torch.count_nonzero(out[no_local])==0),'Nonzero no-local/invalid output row'
   if kind=='zero':assert bool(torch.count_nonzero(out)==0),'Zero input must yield full exact-zero output'
   return {'full_finite':True,'no_local_rows':int(no_local.sum()),'all_no_local_exact_zero':True,'all_zero_fixture_exact_zero':kind=='zero'}
  def fill(f,rows,dtype,lane,kind,generation):
   gen=torch.Generator(device='cpu').manual_seed(731+rows*3+generation*41+lane*7)
   scale={'global':.25,'owned':.5,'foreign':.5,'skew':1.,'clamp':64.,'zero':0.,'invalid':.25}[kind]
   f['x'].copy_(torch.randn((rows,H),generator=gen).to(torch.bfloat16)*scale)
   rid=torch.rand((rows,G),generator=gen).topk(K,-1).indices
   if kind in ('owned','clamp','zero'):rid=args.start_expert+torch.rand((rows,E),generator=gen).topk(K,-1).indices
   if kind=='foreign':rid=(args.start_expert+E+torch.rand((rows,G-E),generator=gen).topk(K,-1).indices)%G
   if kind=='skew':rid=(args.start_expert+(torch.arange(K)[None,:]+generation*7+lane)%E).expand(rows,-1)
   if kind=='invalid':rid[::2]=-1
   w=torch.rand((rows,K),generator=gen);w/=w.sum(-1,keepdim=True)
   f['ids'].copy_(rid.to(dtype));f['weights'].copy_(w)
  for rows in sorted(args.rows):
   engines={}
   for ai,arm in enumerate(ARMS):
    for lane in (0,1):engines[(arm,lane)]=fresh_engine(rows,arm,lane)
   assert len({engines[(a,l)][0].locks.data_ptr() for a in ARMS for l in (0,1)})==4
   for dtype in (torch.int32,torch.int64):
    fs=[]
    for lane in (0,1):
     f={'x':torch.empty((rows,H),dtype=torch.bfloat16,device=dev),'ids':torch.empty((rows,K),dtype=dtype,device=dev),
        'weights':torch.empty((rows,K),dtype=torch.float32,device=dev),'ops':{},'owners':[],'stream':torch.cuda.Stream()}
     for ai,arm in enumerate(ARMS):
      ex,pf,selected_cfg=engines[(arm,lane)];slot=ai*2+lane
      sh=ex.workspace_shapes(rows,2*I,H,K,G,E,None,MoEActivation.SILU);ws=[]
      for shape in sh[:2]:o,v=guard(shape,torch.bfloat16);f['owners'].append(o);ws.append(v)
      oo,out=guard((rows,H),torch.bfloat16);fo,fused=guard((rows,H),torch.bfloat16);f['owners'].extend([oo,fo])
      def call(ex=ex,pf=pf,slot=slot,ws=ws,out=out,fused=fused,f=f,rows=rows,selected_cfg=selected_cfg):
       with use_workspace_lane(slot),set_forward_context(None,vcfg,num_tokens=rows):
        actual=ex.estimate_local_valid_shape_m(f['ids'])
        assert all(v['native_selection']['actual_valid_shape_m']==actual for v in selected_cfg.values()),'Actual native tuning target changed'
        aq,asc,meta,newids,newtw=pf.prepare(f['x'],f['weights'],f['ids'],G,mapping,False,ex.quant_config,defer_input_quant=ex.expects_unquantized_inputs)
        assert newids is None and newtw is None
        ex.apply(fused,aq,layer.w13_weight,layer.w2_weight,f['weights'],f['ids'],MoEActivation.SILU,G,mapping,asc,None,ws[0],ws[1],meta,False)
        pf.finalize(out,fused,f['weights'],f['ids'],False,ex.finalize_weight_and_reduce_impl())
       return out
      f['ops'][arm]={'call':call,'out':out,'fused':fused,'slot':slot,'selected_config':selected_cfg}
     fs.append(f)
    # Warm each privately-owned expert/slot, then capture one shape per arm/lane.
    for lane,f in enumerate(fs):
     fill(f,rows,dtype,lane,'global',0)
     torch.cuda.synchronize()
     with torch.cuda.stream(f['stream']):
      for _ in range(3):
       for op in f['ops'].values():op['call']()
     f['stream'].synchronize()
     for arm,op in f['ops'].items():
      g=torch.cuda.CUDAGraph()
      with torch.cuda.graph(g,stream=f['stream']):op['call']()
      op['graph']=g
    for kind in ('global','owned','foreign','skew','clamp','zero','invalid'):
     for generation in (0,1):
      for lane,f in enumerate(fs):fill(f,rows,dtype,lane,kind,generation)
      torch.cuda.synchronize();before=[[t.clone() for t in (f['x'],f['ids'],f['weights'])] for f in fs]
      eager=[]
      for f in fs:
       with torch.cuda.stream(f['stream']):
        for op in f['ops'].values():op['out'].fill_(13);op['fused'].fill_(19);op['call']()
      torch.cuda.synchronize()
      for f in fs:eager.append({arm:op['out'].clone() for arm,op in f['ops'].items()})
      # Poison destinations before replay: graph/eager equality alone cannot
      # detect an output branch that repeatedly preserves stale memory.
      for f in fs:
       with torch.cuda.stream(f['stream']):
        for op in f['ops'].values():op['out'].fill_(17);op['fused'].fill_(23);op['graph'].replay()
      torch.cuda.synchronize()
      for lane,f in enumerate(fs):
       assert all(torch.equal(t,b) for t,b in zip((f['x'],f['ids'],f['weights']),before[lane])),'Input mutation'
       assert all(bool((o[:2048]==7).all()) and bool((o[-2048:]==7).all()) for o in f['owners']),'Guard corruption'
       full={arm:{'eager':whole_output_checks(eager[lane][arm],f,kind),'graph':whole_output_checks(op['out'],f,kind)} for arm,op in f['ops'].items()}
       checks={arm:metric(op['out'],eager[lane][arm]) for arm,op in f['ops'].items()}
       assert all(pass_metric(m) for m in checks.values()),('Graph/eager failed',checks)
       owned=((f['ids']>=args.start_expert)&(f['ids']<args.start_expert+E)).any(-1)
       take=torch.nonzero(owned).flatten()[:2]
       if len(take)==0:take=torch.arange(min(2,rows),device=dev)
       x,ids,weights=[t[take].cpu() for t in (f['x'],f['ids'],f['weights'])]
       recipe,clamp=oracle(x,ids,weights,True);fp32,_=oracle(x,ids,weights,False)
       recipes={arm:metric(op['out'][take].cpu(),recipe) for arm,op in f['ops'].items()}
       diagnostics={arm:metric(op['out'][take].cpu(),fp32) for arm,op in f['ops'].items()}
       cross=metric(f['ops']['candidate_4warp_n256']['out'],f['ops']['native_8warp']['out'])
       row={'rows':rows,'dtype':str(dtype),'lane':lane,'fixture':kind,'generation':generation,'whole_outputs':full,'graph_eager':checks,
            'recipe_oracle':recipes,'source_fp32_diagnostic':diagnostics,'candidate_baseline_full_output':cross,'oracle_rows':take.cpu().tolist(),'clamped_values':clamp,
            'passed':all(pass_metric(m) for m in recipes.values()) and pass_metric(cross)}
       with (args.output/'records.jsonl').open('a') as o:o.write(json.dumps(row)+'\n')
       report['records'].append(row);emit('numeric',rows=rows,dtype=str(dtype),lane=lane,fixture=kind,generation=generation,passed=row['passed'])
       assert row['passed'],('Independent recipe or candidate/baseline comparison failed',row)
       if kind=='clamp':assert clamp>0,'Clamp fixture did not activate clamp'
    for lane,f in enumerate(fs):fill(f,rows,dtype,lane,'global',3)
    torch.cuda.synchronize()
    def measure(arm,count):
     active=fs[:count];start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
     start.record()
     for f in active:f['stream'].wait_event(start)
     for _ in range(args.iterations):
      for f in active:
       with torch.cuda.stream(f['stream']):f['ops'][arm]['graph'].replay()
     for f in active:torch.cuda.current_stream().wait_stream(f['stream'])
     end.record();end.synchronize()
     return start.elapsed_time(end)/args.iterations
    # Interleaved ABBA blocks, first one lane then two lanes; all raw samples
    # retained. Shared weights/independent locks and scratch match serving better.
    for count in (1,2):
     samples={a:[] for a in ARMS};blocks=[]
     for round_id in range(args.rounds):
      block=[]
      for arm in ('native_8warp','candidate_4warp_n256','candidate_4warp_n256','native_8warp'):
       ms=measure(arm,count);samples[arm].append(ms);block.append({'arm':arm,'ms':ms})
      blocks.append(block)
     med={a:statistics.median(v) for a,v in samples.items()}
     row={'rows':rows,'dtype':str(dtype),'lanes':count,'scope':'completeNativeLocalChain-sharedWeights-noAGRS-noModel',
          'abba_blocks':blocks,'samples_ms':samples,'median_ms':med,'candidate_speedup':med['native_8warp']/med['candidate_4warp_n256']}
     report['timings'].append(row);emit('timing',**row)
    torch.cuda.synchronize()
    for f in fs:
     for op in f['ops'].values():op.pop('call');op.pop('graph')
     f['ops'].clear()
    del fs,f,op,call,g
    torch.cuda.synchronize()
  assert all(tensor_digest(p)==prepared_sha[n] for n,p in prepared_params.items()),'Prepared shared weight mutation'
  assert all(hashlib.sha256(v.numpy().tobytes()).hexdigest()==hostsha[k] for k,v in host.items()),'Original host weight mutation'
  report.update(passed=True,shared_weight_unchanged=True,independent_humming_recipe_tolerance_passed_on_sampled_rows=True,bitwise_streamk_recipe_emulation=False,
                full_output_finite_and_zero_routes_checked=True,model_or_collective_qualified=False)
  emit('complete',passed=True,formal_benchmark=False)
 except BaseException as exc:
  report.update(error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc());raise
 finally:
  (args.output/'summary.json').write_text(json.dumps(report,indent=2));stack.close()

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--run-gpu',action='store_true');p.add_argument('--gpu',type=int,choices=[0],required=True)
 p.add_argument('--model',type=Path,default=Path('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731'))
 p.add_argument('--output',type=Path,required=True);p.add_argument('--start-expert',type=int,choices=[0,64,128,192],default=0)
 p.add_argument('--rows',type=int,nargs='+',default=[160,320]);p.add_argument('--cpu-threads',type=int,default=4)
 p.add_argument('--rounds',type=int,default=5);p.add_argument('--iterations',type=int,default=10)
 p.add_argument('--rel',type=float,default=.06);p.add_argument('--cos',type=float,default=.998)
 a=p.parse_args();assert set(a.rows)<=set((160,320)) and a.rows and len(set(a.rows))==len(a.rows)
 assert a.rounds>=3 and a.iterations>=5 and 0<a.rel<=.06 and .998<=a.cos<=1. and a.cpu_threads>=1
 run(a)
