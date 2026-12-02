"""Block-scaled INT8 SUM with an exact integer accumulator on four ranks."""
import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def block_max(X, S, N: tl.constexpr, GROUP: tl.constexpr, B: tl.constexpr):
    pos=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(X+pos,pos<N,0.0).to(tl.float32)
    grouped=tl.reshape(x,(B//GROUP,GROUP))
    maxima=tl.maximum(tl.max(tl.abs(grouped),1),1.0e-12)
    group=tl.program_id(0)*(B//GROUP)+tl.arange(0,B//GROUP)
    tl.store(S+group,maxima,group<(N+GROUP-1)//GROUP)


@triton.jit
def quantize(X,S,Q,N:tl.constexpr,GROUP:tl.constexpr,B:tl.constexpr):
    pos=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(X+pos,pos<N,0.0).to(tl.float32)
    scale=tl.load(S+pos//GROUP,pos<N,1).to(tl.float32)
    value=x*(31.0/scale)
    value=tl.where(value>=0,tl.floor(value+0.5),tl.ceil(value-0.5))
    tl.store(Q+pos,value,pos<N)


@triton.jit
def dequantize(Q,S,Y,N:tl.constexpr,GROUP:tl.constexpr,B:tl.constexpr):
    pos=tl.program_id(0)*B+tl.arange(0,B)
    q=tl.load(Q+pos,pos<N,0).to(tl.float32)
    scale=tl.load(S+pos//GROUP,pos<N,1).to(tl.float32)
    tl.store(Y+pos,q*(scale/31.0),pos<N)


def all_reduce(x,communicator):
    if x.ndim!=2 or x.dtype!=torch.bfloat16 or not x.is_contiguous():
        raise ValueError('INT8 transport requires 2D contiguous BF16')
    group=8
    scales=torch.empty(triton.cdiv(x.numel(),group),device=x.device,dtype=torch.bfloat16)
    block_max[(triton.cdiv(x.numel(),1024),)](x,scales,x.numel(),group,1024)
    global_scales=communicator.all_reduce(scales,op=dist.ReduceOp.MAX)
    encoded=torch.empty_like(x,dtype=torch.int8)
    quantize[(triton.cdiv(x.numel(),1024),)](x,global_scales,encoded,x.numel(),group,1024)
    # Each rank contributes [-31,31], so a four-rank SUM stays in [-124,124].
    summed=communicator.all_reduce(encoded)
    output=torch.empty_like(x)
    dequantize[(triton.cdiv(x.numel(),1024),)](summed,global_scales,output,x.numel(),group,1024)
    return output
