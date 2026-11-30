"""Independent byte and store-ownership checks, with CUDA hidden."""
import os,sys,ast,json,hashlib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
sys.path.insert(0,str(ROOT.parent))
from moe_fp8_packet_regquant_20261114 import entry
entry.verify_sources()
for p in ROOT.glob("*.py"):ast.parse(p.read_text())
import torch
assert not torch.cuda.is_initialized()
torch.manual_seed(93414)
def quant(x):
    maximum=x.reshape(16,4,32).abs().amax(-1)
    bits=(maximum*torch.tensor(1.0/448.0)).contiguous().view(torch.int32).to(torch.int64)
    bits=torch.where((bits&0x7fffff)!=0,(bits+0x800000)&0x7f800000,bits)
    scale=((bits>>23)&255).to(torch.uint8)
    inv=torch.where(scale==0,torch.zeros_like(maximum),torch.exp2(127-scale.float()))
    payload=(x.reshape(16,4,32)*inv[:,:,None]).to(torch.float8_e4m3fn).view(torch.uint8).reshape(16,128)
    return payload,scale
def candidate(x,valid):
    values=torch.empty(128,2,8)
    for tid in range(128):
        warp,lane=divmod(tid,32);q,c=divmod(lane,4)
        for half in range(2):
            for nt in range(4):
                for j in range(2):
                    values[tid,half,2*nt+j]=x[q+half*8,warp*32+nt*8+c*2+j] if q+half*8<valid else 0
    amax=values.abs().amax(-1)
    amax=torch.maximum(amax,amax[torch.arange(128)^1])
    amax=torch.maximum(amax,amax[torch.arange(128)^2])
    bits=(amax*torch.tensor(1.0/448.0)).contiguous().view(torch.int32).to(torch.int64)
    bits=torch.where((bits&0x7fffff)!=0,(bits+0x800000)&0x7f800000,bits)
    scale=((bits>>23)&255).to(torch.uint8)
    inv=torch.where(scale==0,torch.zeros_like(amax),torch.exp2(127-scale.float()))
    p=(values*inv[:,:,None]).to(torch.float8_e4m3fn).view(torch.uint8)
    out=torch.full((16,128),0xa5,dtype=torch.uint8)
    scales=torch.full((16,4),0xa5,dtype=torch.uint8)
    for tid in range(128):
        warp,lane=divmod(tid,32);q,c=divmod(lane,4)
        for half in range(2):
            row=q+half*8
            if row<valid and c%2==0:
                for nt in range(4):
                    col=warp*32+nt*8+c*2
                    out[row,col:col+2]=p[tid,half,nt*2:nt*2+2]
                    out[row,col+2:col+4]=p[tid^1,half,nt*2:nt*2+2]
            if row<valid and c==0:scales[row,warp]=scale[tid,half]
    return out,scales
numeric=0
for power in (-20,-10,-4,0,4,10,20):
    for kind in ("random","zero","sparse","scale_boundary"):
        x=(torch.randn(16,128)*(2.0**power)).to(torch.bfloat16).float()
        if kind=="zero":x.zero_()
        if kind=="sparse":x[:,::3]=0;x[::3]=0
        if kind=="scale_boundary":
            x.zero_();x[:,::32]=448.0*(2.0**power)
            x[:,1::32]=-448.0*(2.0**power)
        ref,rs=quant(x)
        for valid in (0,1,2,3,7,8,9,15,16):
            actual,sc=candidate(x,valid)
            assert torch.equal(actual[:valid],ref[:valid])
            assert torch.equal(sc[:valid],rs[:valid])
            assert bool((actual[valid:]==0xa5).all()) and bool((sc[valid:]==0xa5).all())
            numeric+=1
coverage=[]
for valid in range(17):
    words=Counter();sf=Counter();partial=[]
    for tid in range(128):
        warp,lane=divmod(tid,32);q,c=divmod(lane,4)
        for half in range(2):
            row=q+half*8
            if row<valid and c%2==0:
                for nt in range(4):words[row*128+warp*32+nt*8+c*2]+=1
            if row<valid and c==0:sf[row*4+warp]+=1
    assert len(words)==valid*32 and len(sf)==valid*4
    assert set(words.values())<={1} and set(sf.values())<={1}
    assert all(a%4==0 and 0<=a<valid*128 for a in words)
    assert set(sf)==set(range(valid*4))
    coverage.append({"valid_rows":valid,"payload_word_writes":len(words),"scale_byte_writes":len(sf)})
tree=ast.parse((ROOT/"register_quant.py").read_text())
shuffles=[]
def visit(node,guard=False):
    if isinstance(node,ast.If):
        for sub in node.body:visit(sub,True)
        for sub in node.orelse:visit(sub,guard)
        return
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=="shuffle_sync_bfly":
        shuffles.append((node.lineno,guard))
    for sub in ast.iter_child_nodes(node):visit(sub,guard)
visit(tree)
assert len(shuffles)==4 and not any(g for _,g in shuffles)
from moe_fp8_packet_regquant_20261114.packet_silu import MoEDynamicKernelSilu
kwargs=dict(sf_vec_size=16,mma_tiler_mn=(16,128),num_topk=6,quant_recipe="w4a8_mx",w4a8_repacked=True)
k=MoEDynamicKernelSilu(**kwargs)
assert k.task3_register_quant
for change in ({"mma_tiler_mn":(32,128)},{"num_topk":5},{"deterministic_output":True}):
    assert not MoEDynamicKernelSilu(**(kwargs|change)).task3_register_quant
import moe_fp8_packet_regquant_20261114.packet_impl as candidate_impl
from packed_fp8_transport_research.fused import packet_impl as original_impl
assert candidate_impl._DYNAMIC_KERNEL_CACHE is not original_impl._DYNAMIC_KERNEL_CACHE
assert not torch.cuda.is_initialized()
report={"status":"CPU_contract_passed","numeric_byte_equivalence_cases":numeric,
    "store_coverage":coverage,"full_mask_shuffle_calls":shuffles,
    "real_kernel_constructor":True,"custom_op_imports_coexist":True,
    "GPU_initialized":False,"actual_MMA_mapping_GPU_probe":"pending",
    "estimated_eliminated_traffic_per_full_M16_N128_slice":{"BF16_shared_store_bytes":4096,"BF16_shared_load_bytes":4096},
    "performance_claim":None}
(ROOT/"cpu-evidence.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
