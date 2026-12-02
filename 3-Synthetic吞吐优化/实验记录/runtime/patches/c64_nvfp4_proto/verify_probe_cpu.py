"""Actualexpert0 payload/scales + native NVFP4/W4A8 Torch CPU oracle smoke."""
from pathlib import Path
import hashlib,json,sys
import torch
assert not torch.cuda.is_initialized()
def forbidden(*args,**kwargs):raise AssertionError('CUDA forbidden in CPU gate')
torch.cuda._lazy_init=forbidden;torch.cuda.init=forbidden
torch.set_num_threads(4)
from scales import Checkpoint,FP4
from probe import load_shard,cpu_oracles
from b12x.moe._shared.kernels import reference as ref
from b12x._lib.intrinsics import swizzle_block_scale
p=Path(__file__).resolve().parent
host=load_shard(torch,Checkpoint('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731'),0,0,1)
for orig,converted,g in [('s13','v13','g13'),('s2','v2','g2')]:
 a=torch.exp2(host[orig].float()-127).repeat_interleave(2,-1)
 b=host[converted].view(torch.float8_e4m3fn).float()*host[g][:,None,None]
 assert torch.equal(a,b)
 for v in FP4:assert torch.equal(a*v,b*v)
 # Native swizzle/unswizzle must roundtrip exact new scale metadata.
 sw=swizzle_block_scale(host[converted].view(torch.float8_e4m3fn))
 rows=host[converted].shape[1];cols=host[converted].shape[2]
 assert torch.equal(ref.unswizzle_block_scale(sw[0],rows,cols),host[converted][0].view(torch.float8_e4m3fn).float())
gen=torch.Generator().manual_seed(731)
x=torch.randn((1,4096),dtype=torch.bfloat16,generator=gen)
ids=torch.zeros((1,1),dtype=torch.int32);weights=torch.ones((1,1),dtype=torch.float32)
outputs=cpu_oracles(torch,host,x,ids,weights,None,ref)
assert all(bool(torch.isfinite(y).all()) and bool(y.abs().max()>0) for y in outputs.values())
assert not torch.cuda.is_initialized()
result=dict(passed=True,cuda_initialized=False,cuda_forbidden=True,actual_expert=0,layer=0,
            payload_hashes=host['inventory'],scale_dequant_exact=True,all16FP4_values_exact=True,
            native_swizzle_unswizzle_exact=True,native_CPU_recipe_oracles_finite=True,
            output_norms={k:float(torch.linalg.vector_norm(v.float())) for k,v in outputs.items()},
            GPU_or_model_executed=False,model_quality_established=False,
            source_sha256=hashlib.sha256((p/'probe.py').read_bytes()).hexdigest())
with (p/'cpu-probe-evidence-001.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:v for k,v in result.items() if k!='payload_hashes'},indent=2))
