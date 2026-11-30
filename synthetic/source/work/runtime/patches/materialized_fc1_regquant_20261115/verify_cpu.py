"""Byte-layout, tail ownership and real constructor checks; never initializes CUDA."""
from pathlib import Path
from collections import Counter
import ast,json,os,sys
R=Path(__file__).resolve().parent
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,str(R.parent))
from materialized_fc1_regquant_20261115.integration import verify_sources
verify_sources()
import torch
torch.set_num_threads(2)
assert not torch.cuda.is_initialized()
torch.manual_seed(151115)
for p in R.glob('*.py'):ast.parse(p.read_text())
from materialized_fc1_regquant_20261115.phase1_register import W4A8MaterializedPhase1Kernel as Candidate
from materialized_fc1_regquant_20261115.reference_phase1 import W4A8MaterializedPhase1Kernel as Reference
constructors=[]
for m in (16,64,128):
    a=Candidate(source_tile_m=m,num_topk=6);b=Reference(source_tile_m=m,num_topk=6)
    assert a.task3_register_epilogue
    assert (a.tile_m,a.tile_n,a.tile_k,a.stages,a.shared_bytes)==(b.tile_m,b.tile_n,b.tile_k,b.stages,b.shared_bytes)
    constructors.append(dict(source_m=m,compute_m=a.tile_m,shared_bytes=a.shared_bytes))
for change in ({'trellis_bits':4},{'n64_repacked':True},{'deterministic_output':True}):
    assert not Candidate(source_tile_m=64,**change).task3_register_epilogue

def quant(x):
    maximum=x.reshape(-1,4,32).abs().amax(-1)
    bits=(maximum*(1.0/448.0)).contiguous().view(torch.int32).to(torch.int64)
    bits=torch.where((bits&0x7fffff)!=0,(bits+0x800000)&0x7f800000,bits)
    scale=((bits>>23)&255).to(torch.uint8)
    inv=torch.where(scale==0,torch.zeros_like(maximum),torch.exp2(127-scale.float()))
    p=(x.reshape(-1,4,32)*inv[:,:,None]).to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1,128)
    return p,scale

def candidate(x,valid):
    M=x.shape[0]
    vals=torch.zeros(M//16,128,2,8)
    tid=torch.arange(128);warp=tid//32;q=(tid%32)//4;c=tid%4
    for b in range(M//16):
        for half in range(2):
            row=b*16+q+half*8
            for nt in range(4):
                for j in range(2):
                    col=warp*32+nt*8+c*2+j
                    vals[b,:,half,nt*2+j]=torch.where(row<valid,x[row,col],0.0)
    maximum=vals.abs().amax(-1)
    maximum=torch.maximum(maximum,maximum[:,tid^1])
    maximum=torch.maximum(maximum,maximum[:,tid^2])
    bits=(maximum*(1.0/448.0)).contiguous().view(torch.int32).to(torch.int64)
    bits=torch.where((bits&0x7fffff)!=0,(bits+0x800000)&0x7f800000,bits)
    scale=((bits>>23)&255).to(torch.uint8)
    inv=torch.where(scale==0,torch.zeros_like(maximum),torch.exp2(127-scale.float()))
    packed=(vals*inv[:,:,:,None]).to(torch.float8_e4m3fn).view(torch.uint8)
    out=torch.full((M,128),0xa5,dtype=torch.uint8)
    sc=torch.full((M,4),0xa5,dtype=torch.uint8)
    for b in range(M//16):
        for half in range(2):
            row=b*16+q+half*8
            ids=tid[(row<valid)&(c%2==0)]
            for nt in range(4):
                col=warp[ids]*32+nt*8+c[ids]*2
                for j in range(4):
                    out[row[ids],col+j]=packed[b,ids if j<2 else ids^1,half,nt*2+j%2]
            ids=tid[(row<valid)&(c==0)]
            sc[row[ids],warp[ids]]=scale[b,ids,half]
    return out,sc

from materialized_fc1_regquant_20261115.gate_launch import Launch
for source_m in (16,64,128):
    adapter=Launch(Candidate(source_tile_m=source_m,num_topk=6),64,source_m)
    assert adapter.rows==64*source_m and adapter.inter_words==adapter.rows*2112//4
numeric=0
for M in (16,64):
    for power in (-20,-4,0,10,20):
        for kind in ('random','zero','scale_boundary'):
            x=(torch.randn(M,128)*(2.0**power)).to(torch.bfloat16).float()
            if kind=='zero':x.zero_()
            if kind=='scale_boundary':
                x.zero_();x[:,::32]=448*(2.0**power);x[:,1::32]=-448*(2.0**power)
            p,s=quant(x)
            for valid in range(M+1):
                a,b=candidate(x,valid)
                assert torch.equal(a[:valid],p[:valid]) and torch.equal(b[:valid],s[:valid])
                assert bool((a[valid:]==0xa5).all()) and bool((b[valid:]==0xa5).all())
                numeric+=1
coverage=[]
for source in (16,64,128):
    M=16 if source==16 else 64
    for half_tile in range(source//M):
        for valid in range(M+1):
            physical=source*3+half_tile*M;capacity=source*9;Itiles=16
            payload=Counter();scales=Counter()
            for blk in range(M//16):
                for tid in range(128):
                    warp,lane=divmod(tid,32);q,c=divmod(lane,4)
                    for half in range(2):
                        row=blk*16+q+half*8
                        if row<valid and c%2==0:
                            for nt in range(4):
                                word=(physical+row)*(Itiles*32)+7*32+(warp*32+nt*8+c*2)//4
                                payload[word]+=1
                        if row<valid and c==0:
                            sfword=capacity*(Itiles*32)+7*capacity+physical+row
                            scales[sfword*4+warp]+=1
            assert len(payload)==valid*32 and set(payload.values())<={1}
            assert len(scales)==valid*4 and set(scales.values())<={1}
            expected_sf={((capacity*Itiles*32+7*capacity+physical+row)*4+warp) for row in range(valid) for warp in range(4)}
            assert set(scales)==expected_sf
            coverage.append((source,half_tile,valid))
# Shuffles cannot be nested under row-valid or even-lane conditions.
shuffles=[]
def visit(node,guard=False):
    if isinstance(node,ast.If):
        for sub in node.body:visit(sub,True)
        for sub in node.orelse:visit(sub,guard)
        return
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='shuffle_sync_bfly':
        shuffles.append((node.lineno,guard))
    for sub in ast.iter_child_nodes(node):visit(sub,guard)
visit(ast.parse((R/'register_quant.py').read_text()))
assert len(shuffles)==4 and not any(g for _,g in shuffles)
old=(R/'reference_phase1.py').read_text();new=(R/'phase1_register.py').read_text()
a='    @cute.jit\n    def _run_task(';b='        epilogue_base = smem_base'
oldbody=old[old.index(a):old.index(b,old.index(a))]
newbody=new[new.index(a):new.index('        if cutlass.const_expr(self.task3_register_epilogue)',new.index(a))]
assert oldbody==newbody
assert not torch.cuda.is_initialized()
report={'status':'CPU_contract_passed','byte_equivalence_cases':numeric,
    'tail_and_destination_ownership_cases':len(coverage),'constructors':constructors,
    'converged_shuffle_calls':shuffles,'FC1_mainloop_source_identical':True,
    'GPU_initialized':False,'actual_GPU_correctness':'pending','formal_throughput_claim':None,
    'removed_BF16_shared_bytes_per_full_task':{'M16':8192,'M64':32768},
    'removed_epilogue_CTA_barriers_per_task':2}
(R/'cpu-evidence.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
