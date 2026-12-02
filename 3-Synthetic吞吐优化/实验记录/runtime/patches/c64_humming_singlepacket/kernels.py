"""Pure byte pack/unpack from qualified gate002. Imported only at install."""
import triton
import triton.language as tl
@triton.jit
def pack_fields(q,s,w,ids,p,N:tl.constexpr,STRIDE:tl.constexpr,IDBYTES:tl.constexpr,B:tl.constexpr):
 row=tl.program_id(0);j=tl.arange(0,B)
 v=tl.full((B,),0,tl.uint8)
 qv=tl.load(q+row*4096+j,mask=j<4096,other=0)
 sv=tl.load(s+row*128+j-4096,mask=(j>=4096)&(j<4224),other=0)
 wv=tl.load(w+row*24+j-4224,mask=(j>=4224)&(j<4248),other=0)
 iv=tl.load(ids+row*IDBYTES+j-4248,mask=(j>=4248)&(j<4248+IDBYTES),other=0)
 v=tl.where(j<4096,qv,v);v=tl.where((j>=4096)&(j<4224),sv,v)
 v=tl.where((j>=4224)&(j<4248),wv,v);v=tl.where((j>=4248)&(j<4248+IDBYTES),iv,v)
 tl.store(p+row*STRIDE+j,v,mask=j<STRIDE)

@triton.jit
def unpack_fields(p,q,s,w,ids,N:tl.constexpr,STRIDE:tl.constexpr,IDBYTES:tl.constexpr,B:tl.constexpr):
 row=tl.program_id(0);j=tl.arange(0,B);v=tl.load(p+row*STRIDE+j,mask=j<STRIDE,other=0)
 tl.store(q+row*4096+j,v,mask=j<4096)
 tl.store(s+row*128+j-4096,v,mask=(j>=4096)&(j<4224))
 tl.store(w+row*24+j-4224,v,mask=(j>=4224)&(j<4248))
 tl.store(ids+row*IDBYTES+j-4248,v,mask=(j>=4248)&(j<4248+IDBYTES))
