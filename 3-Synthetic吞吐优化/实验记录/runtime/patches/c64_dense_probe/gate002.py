from pathlib import Path
import os,json,time,statistics,hashlib
R=Path(__file__).resolve().parents[3];ID='dense-b12x-gate-002';O=R/'results'/ID
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and not os.environ.get('TASK4_RUNTIME') and not os.environ.get('PYTHONPATH')
import torch
from safetensors import safe_open
from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import FP8ScaledMMLinearLayerConfig
from vllm.model_executor.kernels.linear.scaled_mm.b12x import B12xFp8BlockScaledMMKernel
from vllm.model_executor.kernels.linear.scaled_mm.deep_gemm import DeepGemmFp8BlockScaledMMKernel
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8Dynamic128Sym,kFp8Static128BlockE8M0Sym
from vllm.model_executor.layers.quantization.utils.fp8_utils import _upcast_e8m0_to_fp32
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(0);dev=torch.device('cuda',0)
M=Path('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731');idx=json.loads((M/'model.safetensors.index.json').read_text())['weight_map']
def tensor(key):
 with safe_open(str(M/idx[key]),framework='pt',device='cpu') as h:return h.get_tensor(key).to(dev)
def metric(a,b):
 x=a.float().flatten();y=b.float().flatten();rel=float((x-y).norm()/y.norm().clamp_min(1e-20));cos=float(torch.dot(x,y)/(x.norm()*y.norm()).clamp_min(1e-20));return {'relL2':rel,'cosine':cos,'finite':bool(torch.isfinite(x).all()),'passed':bool(torch.isfinite(x).all()) and rel<.06 and cos>.998}
def timing(fun):
 for _ in range(3):fun()
 torch.cuda.synchronize();ts=[]
 for _ in range(5):
  a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
  for _ in range(10):fun()
  b.record();b.synchronize();ts.append(a.elapsed_time(b)/10)
 return statistics.median(ts)
from vllm.config import VllmConfig,set_current_vllm_config
_ctx=set_current_vllm_config(VllmConfig());_ctx.__enter__()
records=[]
for prefix in ['layers.0.attn.wq_a','layers.0.attn.wq_b','layers.0.attn.wkv','layers.0.attn.wo_b','layers.0.ffn.shared_experts.w1','layers.0.ffn.shared_experts.w2','mtp.0.main_proj']:
 w=tensor(prefix+'.weight');ws=tensor(prefix+'.scale');N,K=w.shape;scale=_upcast_e8m0_to_fp32(ws).float();dequant=w.float()*scale.repeat_interleave(128,0).repeat_interleave(128,1)[:N,:K]
 cfg=FP8ScaledMMLinearLayerConfig(weight_quant_key=kFp8Static128BlockE8M0Sym,activation_quant_key=kFp8Dynamic128Sym,weight_shape=(N,K),input_dtype=torch.bfloat16,out_dtype=torch.bfloat16)
 kernels={};layers={}
 for name,cls in [('deepgemm',DeepGemmFp8BlockScaledMMKernel),('b12x',B12xFp8BlockScaledMMKernel)]:
  layer=torch.nn.Module();layer.weight=torch.nn.Parameter(w.clone(),requires_grad=False);layer.weight_scale_inv=torch.nn.Parameter(ws.clone(),requires_grad=False);layer.weight_block_size=[128,128];layer.input_scale=None
  kernel=cls(cfg);kernel.process_weights_after_loading(layer);kernels[name]=kernel;layers[name]=layer
 for rows in [1,16,80,160,320,4175]:
  x=torch.empty((rows,K),device=dev,dtype=torch.bfloat16);g=torch.Generator(device='cpu').manual_seed(rows+K);x.copy_(torch.randn((rows,K),generator=g).to(torch.bfloat16)*.2)
  graphs={};outputs={};stream=torch.cuda.Stream();torch.cuda.synchronize()
  for name,kernel in kernels.items():
   with torch.cuda.stream(stream):
    for _ in range(3):kernel.apply_weights(layers[name],x)
   stream.synchronize();graph=torch.cuda.CUDAGraph()
   with torch.cuda.graph(graph,stream=stream):outputs[name]=kernel.apply_weights(layers[name],x)
   graphs[name]=graph
  checks=[]
  for generation,factor in [(0,.2),(1,2.)]:
   x.copy_(torch.randn((rows,K),generator=g).to(torch.bfloat16)*factor);torch.cuda.synchronize();before=x.clone();ref=x.float()@dequant.T
   for name,kernel in kernels.items():
    for mode in ['eager','graph']:
     if mode=='eager':out=kernel.apply_weights(layers[name],x)
     else:graphs[name].replay();out=outputs[name]
     torch.cuda.synchronize();m=metric(out,ref);m.update(backend=name,mode=mode,generation=generation,input_immutable=torch.equal(before,x));checks.append(m)
  good=all(c['passed'] and c['input_immutable'] for c in checks);times={name:{'eager_ms':timing(lambda n=name:kernels[n].apply_weights(layers[n],x)),'graph_ms':timing(graphs[name].replay)} for name in kernels};row={'prefix':prefix,'rows':rows,'N':N,'K':K,'checks':checks,'passed':good,'times':times,'graph_speedup':times['deepgemm']['graph_ms']/times['b12x']['graph_ms'],'oracle':'FP32 originalFP8weight expanded with originalUE8M0 scales, BF16input before activationquantization','official_score':False}
  records.append(row)
  with (O/'records.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  print(json.dumps({k:row[k] for k in ['prefix','rows','passed','times','graph_speedup']}),flush=True)
  assert good,'dense correctness gate failed'
  del graphs,outputs,x,ref,before,out;torch.cuda.synchronize()
 del w,ws,dequant,layers,kernels,scale;torch.cuda.empty_cache()
(O/'summary.json').write_text(json.dumps({'passed':True,'physical_GPU':0,'records':records,'standalone':True,'full_model_qualified':False,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
