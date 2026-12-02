"""Exact source-rank K32 MXFP8 quantizer using the native B12X intrinsic."""
from __future__ import annotations
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from b12x._lib.intrinsics import quantize_block_fp8_mx, fmax_f32, fabs_f32
from b12x._lib.compiler import compile as b12x_compile, KernelCompileSpec
from b12x._lib.utils import make_ptr, current_cuda_stream

class SourceQuant:
    @cute.jit
    def __call__(self, a_ptr: cute.Pointer, q_ptr: cute.Pointer, s_ptr: cute.Pointer,
                 blocks: cutlass.Int32, stream: cuda.CUstream):
        a=cute.make_tensor(a_ptr,cute.make_layout((blocks*32,),stride=(1,)))
        q=cute.make_tensor(q_ptr,cute.make_layout((blocks*32,),stride=(1,)))
        s=cute.make_tensor(s_ptr,cute.make_layout((blocks,),stride=(1,)))
        self.kernel(a,q,s,blocks).launch(grid=(cute.ceil_div(blocks,128),1,1),block=(128,1,1),stream=stream)
    @cute.kernel
    def kernel(self,a:cute.Tensor,q:cute.Tensor,s:cute.Tensor,blocks:cutlass.Int32):
        tid,_,_=cute.arch.thread_idx();bid,_,_=cute.arch.block_idx()
        idx=cutlass.Int32(bid*128+tid)
        if idx<blocks:
            values=cute.make_rmem_tensor((32,),cutlass.Float32)
            amax=cutlass.Float32(0)
            for j in cutlass.range_constexpr(32):
                value=cutlass.Float32(a[idx*32+j])
                values[j]=value
                amax=fmax_f32(amax,fabs_f32(value))
            payload,scale=quantize_block_fp8_mx(values,amax)
            for word in cutlass.range_constexpr(8):
                for byte in cutlass.range_constexpr(4):
                    q[idx*32+word*4+byte]=cutlass.Uint8((payload[word]>>cutlass.Uint32(byte*8))&cutlass.Uint32(255))
            s[idx]=cutlass.Uint8(scale&cutlass.Uint32(255))

_CACHE={}
def warmup():
    device=torch.cuda.current_device()
    if device not in _CACHE:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prewarm source quantizer before CUDA graph capture")
        def fake(dtype):return make_ptr(dtype,16,cute.AddressSpace.gmem,assumed_align=16)
        _CACHE[device]=b12x_compile(SourceQuant(),fake(cutlass.BFloat16),fake(cutlass.Uint8),fake(cutlass.Uint8),cutlass.Int32(1),current_cuda_stream(),compile_spec=KernelCompileSpec.from_key("integration.task4_packet_service_fp8_v1.source_quant",1,()))
    return _CACHE[device]

@torch.library.custom_op("task4_packet_service_fp8_v1::source_quant",mutates_args=())
def quantize(a:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    if a.ndim!=2 or a.dtype!=torch.bfloat16 or not a.is_contiguous() or a.device.type!="cuda" or a.shape[1]%32:
        raise ValueError("Source quantizer expects contiguous CUDA BF16[M,K], K%32=0")
    q=torch.empty(a.shape,dtype=torch.uint8,device=a.device)
    s=torch.empty((a.shape[0],a.shape[1]//32),dtype=torch.uint8,device=a.device)
    if a.shape[0]:
        compiled=warmup()
        def ptr(dtype,t):return make_ptr(dtype,t.data_ptr(),cute.AddressSpace.gmem,assumed_align=16)
        compiled(ptr(cutlass.BFloat16,a),ptr(cutlass.Uint8,q),ptr(cutlass.Uint8,s),a.numel()//32,current_cuda_stream())
    return q,s

@quantize.register_fake
def _(a):
    return torch.empty_like(a,dtype=torch.uint8),torch.empty((a.shape[0],a.shape[1]//32),dtype=torch.uint8,device=a.device)
