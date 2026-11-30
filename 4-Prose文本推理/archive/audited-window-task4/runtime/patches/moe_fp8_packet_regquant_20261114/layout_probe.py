"""Actual SM120 QMMA fragment and shared-epilogue byte probe (GPU gate only)."""
import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cutlass_dsl import Int32,Uint8,Uint32
from b12x._lib.intrinsics import (
    cvt_f32x4_to_e4m3x4,e2m1x8_to_qmma_e2m1x8,
    mxfp8_mma_m16n8k32_f32_e2m1,shared_ptr_to_u32,
)
from b12x._lib.compiler import compile as b12x_compile, KernelCompileSpec
from b12x._lib.utils import make_ptr,current_cuda_stream
from .register_quant import quantize_registers_to_shared
class LayoutProbe:
    @cute.jit
    def __call__(self,out_ptr:cute.Pointer,byte_ptr:cute.Pointer,scale_ptr:cute.Pointer,
                 valid:cutlass.Int32,case:cutlass.Int32,stream:cuda.CUstream):
        out=cute.make_tensor(out_ptr,cute.make_layout((16,128),stride=(128,1)))
        payload=cute.make_tensor(byte_ptr,cute.make_layout((2048,),stride=(1,)))
        scales=cute.make_tensor(scale_ptr,cute.make_layout((64,),stride=(1,)))
        self.kernel(out,payload,scales,valid,case).launch(grid=(1,1,1),block=(128,1,1),stream=stream)
    @cute.kernel
    def kernel(self,out:cute.Tensor,payload:cute.Tensor,scales:cute.Tensor,
               valid:cutlass.Int32,case:cutlass.Int32):
        tid,_,_=cute.arch.thread_idx()
        tid=Int32(tid);warp=tid>>Int32(5);lane=tid&Int32(31)
        q=lane>>Int32(2);c=lane&Int32(3)
        allocator=utils.SmemAllocator()
        sm=allocator.allocate_tensor(Uint32,cute.make_layout((528,),stride=(1,)),byte_alignment=16)
        for i in cutlass.range_constexpr(5):
            idx=tid+Int32(i*128)
            if idx<Int32(528):sm[idx]=Uint32(0xa5a5a5a5)
        cute.arch.sync_threads()
        base=shared_ptr_to_u32(sm.iterator)
        values=cute.make_rmem_tensor((2,8),cutlass.Float32)
        values.fill(0.0)
        av0=(q.to(cutlass.Float32)+cutlass.Float32(1.0))*cutlass.Float32(0.5)
        av1=(q.to(cutlass.Float32)+cutlass.Float32(9.0))*cutlass.Float32(0.5)
        a0=cvt_f32x4_to_e4m3x4(av0,av0,av0,av0)
        a1=cvt_f32x4_to_e4m3x4(av1,av1,av1,av1)
        for nt in cutlass.range_constexpr(4):
            n=warp*Int32(32)+Int32(nt*8)+q
            nibble=((n+case)%Int32(7)+Int32(1)).to(Uint32)
            b0,b1=e2m1x8_to_qmma_e2m1x8(nibble*Uint32(0x11111111))
            d0,d1,d2,d3=mxfp8_mma_m16n8k32_f32_e2m1(
                cutlass.Float32(0),cutlass.Float32(0),cutlass.Float32(0),cutlass.Float32(0),
                a0,a1,a0,a1,b0,b1,Uint32(0x7f7f7f7f),Uint32(0x7f7f7f7f),
                bid_a=0,bid_b=0)
            col=warp*Int32(32)+Int32(nt*8)+c*Int32(2)
            out[q,col]=d0;out[q,col+Int32(1)]=d1
            out[q+Int32(8),col]=d2;out[q+Int32(8),col+Int32(1)]=d3
            if q<valid:
                values[0,nt*2]=d0.to(cutlass.BFloat16).to(cutlass.Float32)
                values[0,nt*2+1]=d1.to(cutlass.BFloat16).to(cutlass.Float32)
            if q+Int32(8)<valid:
                values[1,nt*2]=d2.to(cutlass.BFloat16).to(cutlass.Float32)
                values[1,nt*2+1]=d3.to(cutlass.BFloat16).to(cutlass.Float32)
        quantize_registers_to_shared(values,tid,valid,base,base+Int32(2048))
        cute.arch.sync_threads()
        sm8=cute.recast_tensor(sm,Uint8)
        for i in cutlass.range_constexpr(16):
            idx=tid+Int32(i*128);payload[idx]=sm8[idx]
        if tid<Int32(64):scales[tid]=sm8[Int32(2048)+tid]

def run():
    def fake(dtype):return make_ptr(dtype,16,cute.AddressSpace.gmem,assumed_align=16)
    compiled=b12x_compile(LayoutProbe(),fake(cutlass.Float32),fake(Uint8),fake(Uint8),
        Int32(16),Int32(0),current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key("integration.task3_regquant.layout_probe",1,()))
    out=torch.empty((16,128),dtype=torch.float32,device="cuda")
    payload=torch.empty((16,128),dtype=torch.uint8,device="cuda")
    scale=torch.empty((16,4),dtype=torch.uint8,device="cuda")
    def ptr(dtype,t):return make_ptr(dtype,t.data_ptr(),cute.AddressSpace.gmem,assumed_align=16)
    checks=[]
    decode=torch.tensor([0,.5,1,1.5,2,3,4,6],device="cuda")
    rows=(torch.arange(16,device="cuda").float()+1)*.5
    for case in range(7):
        weight=decode[(torch.arange(128,device="cuda")+case)%7+1]
        expected=rows[:,None]*weight[None,:]*32
        rounded=expected.to(torch.bfloat16).float()
        maximum=rounded.reshape(16,4,32).abs().amax(-1)
        bits=(maximum*(1.0/448.0)).contiguous().view(torch.int32).to(torch.int64)
        bits=torch.where((bits&0x7fffff)!=0,(bits+0x800000)&0x7f800000,bits)
        refscale=((bits>>23)&255).to(torch.uint8)
        inv=torch.where(refscale==0,torch.zeros_like(maximum),torch.exp2(127-refscale.float()))
        refpayload=(rounded.reshape(16,4,32)*inv[:,:,None]).to(torch.float8_e4m3fn).view(torch.uint8).reshape(16,128)
        for valid in range(17):
            compiled(ptr(cutlass.Float32,out),ptr(Uint8,payload),ptr(Uint8,scale),
                     valid,case,current_cuda_stream())
            torch.cuda.synchronize()
            assert torch.equal(out,expected),{"kind":"actual_QMMA_fragment_layout","case":case,"valid":valid,"max_error":float((out-expected).abs().max())}
            assert torch.equal(payload[:valid],refpayload[:valid])
            assert torch.equal(scale[:valid],refscale[:valid])
            assert bool((payload[valid:]==0xa5).all()) and bool((scale[valid:]==0xa5).all())
            checks.append({"case":case,"valid_rows":valid,"raw_QMMA_exact":True,"quant_bytes_exact":True,"tail_guard":True})
    return {"status":"actual_QMMA_layout_and_epilogue_passed","checks":checks}
