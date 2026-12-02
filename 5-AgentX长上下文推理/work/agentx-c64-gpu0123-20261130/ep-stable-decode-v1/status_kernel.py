"""Diagnostic status counters only; never model/index data."""
from vllm.triton_utils import triton,tl


@triton.jit
def aggregate(status,sticky,N:tl.constexpr,B:tl.constexpr):
    idx=tl.arange(0,B)
    error=tl.load(status+idx*4,idx<N,other=0)
    amb=tl.load(status+idx*4+1,idx<N,other=0)
    tl.atomic_max(sticky,tl.max(error,0))
    tl.atomic_add(sticky+1,1)
    tl.atomic_add(sticky+2,N)
    tl.atomic_add(sticky+3,tl.sum(amb,0))
