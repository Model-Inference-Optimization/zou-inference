# SPDX-License-Identifier: Apache-2.0
# Derived from the vLLM mHC post TileLang kernel; see source-pins.json.
"""Post reconstruction + BF16 rounding + aux mean without the 4H tensor."""
from __future__ import annotations
import torch
from vllm.tilelang_utils import T, tilelang, tilelang_jit
from vllm.model_executor.kernels.mhc.tilelang_kernels import ENABLE_PDL

@tilelang_jit
def post_mean_kernel(a,b,c,d,y,hc:int,hidden:int,n_thr:int=128,h_blk:int=1024) -> tilelang.JITKernel:
    n=T.dynamic("num_tokens")
    a:T.Tensor((n,hc,hc),T.float32)
    b:T.Tensor((n,hc,hidden),T.bfloat16)
    c:T.Tensor((n,hc),T.float32)
    d:T.Tensor((n,hidden),T.bfloat16)
    y:T.Tensor((n,hidden),T.bfloat16)
    with T.Kernel(n,threads=n_thr) as i_n:
        b_shared=T.alloc_shared((hc,h_blk),T.bfloat16)
        d_shared=T.alloc_shared(h_blk,T.bfloat16)
        x_local=T.alloc_fragment((hc,h_blk),T.float32)
        rounded=T.alloc_shared((hc,h_blk),T.bfloat16)
        b_local=T.alloc_fragment((hc,h_blk),T.float32)
        d_local=T.alloc_fragment(h_blk,T.float32)
        a_local=T.alloc_fragment((hc,hc),T.float32)
        c_local=T.alloc_fragment(hc,T.float32)
        mean_local=T.alloc_fragment(h_blk,T.float32)
        if ENABLE_PDL:T.pdl_sync()
        T.copy(a[i_n,0,0],a_local)
        T.copy(c[i_n,0],c_local)
        for i0_h in T.Serial(hidden//h_blk):
            T.copy(b[i_n,0,i0_h*h_blk],b_shared)
            T.copy(d[i_n,i0_h*h_blk],d_shared)
            T.copy(b_shared,b_local)
            T.copy(d_shared,d_local)
            # Exact native FP32 expression and source-component accumulation order.
            for i_hco,i1_h in T.Parallel(hc,h_blk):
                x_local[i_hco,i1_h]=c_local[i_hco]*d_local[i1_h]
                for i_hci in T.vectorized(hc):
                    x_local[i_hco,i1_h]+=a_local[i_hci,i_hco]*b_local[i_hci,i1_h]
            # Copy to BF16 shared storage retains native intermediate rounding
            # and makes the four HC components addressable to every mean lane.
            T.copy(x_local,rounded)
            T.sync_threads()
            for i1_h in T.Parallel(h_blk):
                # Torch Reduce.cuh vt0=4, no warp split for reduction length four.
                mean_local[i1_h]=(((T.float32(rounded[0,i1_h])+T.float32(rounded[1,i1_h]))+T.float32(rounded[2,i1_h]))+T.float32(rounded[3,i1_h]))*T.float32(0.25)
            T.copy(mean_local,y[i_n,i0_h*h_blk])
        if ENABLE_PDL:T.pdl_trigger()

def launch(x,residual,post_mix,comb_mix):
    if x.dtype!=torch.bfloat16 or residual.dtype!=torch.bfloat16:
        raise ValueError("BF16 x/residual required")
    if post_mix.dtype!=torch.float32 or comb_mix.dtype!=torch.float32:
        raise ValueError("FP32 mixing coefficients required")
    n,h=x.shape
    if h!=4096 or tuple(residual.shape)!=(n,4,h) or tuple(post_mix.shape) not in ((n,4),(n,4,1)) or tuple(comb_mix.shape)!=(n,4,4):
        raise ValueError("Qualified only for target H4096 hc4")
    if any(not t.is_contiguous() for t in (x,residual,post_mix,comb_mix)):
        raise ValueError("Contiguous native mHC inputs required")
    out=torch.empty((n,h),dtype=x.dtype,device=x.device)
    if n:post_mean_kernel(comb_mix,residual,post_mix.reshape(n,4),x,out,4,h)
    return out

@torch.library.custom_op("task3_mhc_aux::post_mean",mutates_args=())
def post_mean(x:torch.Tensor,residual:torch.Tensor,post_mix:torch.Tensor,comb_mix:torch.Tensor)->torch.Tensor:
    return launch(x,residual,post_mix,comb_mix)

@post_mean.register_fake
def _fake(x,residual,post_mix,comb_mix):
    return torch.empty_like(x)
