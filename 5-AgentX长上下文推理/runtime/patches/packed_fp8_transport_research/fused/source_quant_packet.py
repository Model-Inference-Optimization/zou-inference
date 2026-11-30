"""Native B12X MXFP8 intrinsic writes directly into the NCCL packet.

No standalone q/scale tensors and no post-quant pack kernel. The producer
also copies exact route-weight/ID bytes and initializes only alignment gaps.
"""
from __future__ import annotations
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from b12x._lib.intrinsics import quantize_block_fp8_mx, fmax_f32, fabs_f32
from b12x._lib.compiler import compile as b12x_compile, KernelCompileSpec
from b12x._lib.utils import make_ptr,current_cuda_stream
from .packet_layout import PacketLayout

class SourceQuantPacket:
    def __init__(self,hidden,topk,id_bytes):
        layout=PacketLayout.make(hidden,topk,id_bytes)
        self.hidden=hidden;self.groups=hidden//32;self.topk=topk;self.id_bytes=id_bytes
        self.scale_offset=layout.scale_offset;self.weight_offset=layout.weight_offset
        self.id_offset=layout.id_offset;self.row_bytes=layout.row_bytes
    @cute.jit
    def __call__(self,a_ptr:cute.Pointer,w_ptr:cute.Pointer,i_ptr:cute.Pointer,p_ptr:cute.Pointer,
                 rows:cutlass.Int32,stream:cuda.CUstream):
        a=cute.make_tensor(a_ptr,cute.make_layout((rows*self.hidden,),stride=(1,)))
        w=cute.make_tensor(w_ptr,cute.make_layout((rows*self.topk*4,),stride=(1,)))
        ids=cute.make_tensor(i_ptr,cute.make_layout((rows*self.topk*self.id_bytes,),stride=(1,)))
        packet=cute.make_tensor(p_ptr,cute.make_layout((rows*self.row_bytes,),stride=(1,)))
        self.kernel(a,w,ids,packet,rows*self.groups).launch(
            grid=(cute.ceil_div(rows*self.groups,128),1,1),block=(128,1,1),stream=stream)
    @cute.kernel
    def kernel(self,a:cute.Tensor,w:cute.Tensor,ids:cute.Tensor,packet:cute.Tensor,blocks:cutlass.Int32):
        tid,_,_=cute.arch.thread_idx();bid,_,_=cute.arch.block_idx()
        idx=cutlass.Int32(bid*128+tid)
        if idx<blocks:
            row=idx//self.groups;group=idx%self.groups;base=row*self.row_bytes
            values=cute.make_rmem_tensor((32,),cutlass.Float32)
            amax=cutlass.Float32(0)
            for j in cutlass.range_constexpr(32):
                value=cutlass.Float32(a[idx*32+j])
                values[j]=value
                amax=fmax_f32(amax,fabs_f32(value))
            payload,scale=quantize_block_fp8_mx(values,amax)
            for word in cutlass.range_constexpr(8):
                for byte in cutlass.range_constexpr(4):
                    packet[base+group*32+word*4+byte]=cutlass.Uint8(
                        (payload[word]>>cutlass.Uint32(byte*8))&cutlass.Uint32(255))
            packet[base+self.scale_offset+group]=cutlass.Uint8(scale&cutlass.Uint32(255))
            if group==0:
                for byte in cutlass.range_constexpr(self.topk*4):
                    packet[base+self.weight_offset+byte]=w[row*self.topk*4+byte]
                for byte in cutlass.range_constexpr(self.topk*self.id_bytes):
                    packet[base+self.id_offset+byte]=ids[row*self.topk*self.id_bytes+byte]
                for byte in cutlass.range_constexpr(self.hidden,self.scale_offset):
                    packet[base+byte]=cutlass.Uint8(0)
                for byte in cutlass.range_constexpr(self.scale_offset+self.groups,self.weight_offset):
                    packet[base+byte]=cutlass.Uint8(0)
                for byte in cutlass.range_constexpr(self.weight_offset+self.topk*4,self.id_offset):
                    packet[base+byte]=cutlass.Uint8(0)
                for byte in cutlass.range_constexpr(self.id_offset+self.topk*self.id_bytes,self.row_bytes):
                    packet[base+byte]=cutlass.Uint8(0)

_CACHE={}
def warmup(hidden,topk,id_bytes):
    device=torch.cuda.current_device();key=(device,hidden,topk,id_bytes)
    if key not in _CACHE:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prewarm packet quantizer before capture")
        def fake(dtype,alignment=16):return make_ptr(dtype,16,cute.AddressSpace.gmem,assumed_align=alignment)
        _CACHE[key]=b12x_compile(SourceQuantPacket(hidden,topk,id_bytes),
            fake(cutlass.BFloat16),fake(cutlass.Uint8,1),fake(cutlass.Uint8,1),fake(cutlass.Uint8),
            cutlass.Int32(1),current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("integration.task3_agrs_fp8.quant_to_packet",1,key[1:]))
    return _CACHE[key]

def quantize_packet(a,weights,ids):
    if a.ndim!=2 or a.dtype!=torch.bfloat16 or a.device.type!="cuda" or not a.is_contiguous() or a.shape[1]%32:
        raise ValueError("Contiguous CUDA BF16[M,H], H%32=0 required")
    if weights.ndim!=2 or weights.dtype!=torch.float32 or not weights.is_contiguous() or weights.device!=a.device:
        raise ValueError("Contiguous FP32 routing weights required")
    if ids.dtype not in (torch.int32,torch.int64) or ids.shape!=weights.shape or not ids.is_contiguous() or ids.device!=a.device or ids.shape[0]!=a.shape[0]:
        raise ValueError("Contiguous matching int32/int64 routing IDs required")
    if a.data_ptr()%16:raise ValueError("BF16 activation base must meet native 16-byte alignment")
    layout=PacketLayout.make(a.shape[1],weights.shape[1],ids.element_size())
    packet=torch.empty((a.shape[0],layout.row_bytes),dtype=torch.uint8,device=a.device)
    if a.shape[0]:
        compiled=warmup(layout.hidden,layout.topk,layout.id_bytes)
        def ptr(dtype,t,alignment=16):return make_ptr(dtype,t.data_ptr(),cute.AddressSpace.gmem,assumed_align=alignment)
        compiled(ptr(cutlass.BFloat16,a),ptr(cutlass.Uint8,weights,1),ptr(cutlass.Uint8,ids,1),
                 ptr(cutlass.Uint8,packet),a.shape[0],current_cuda_stream())
    return packet
