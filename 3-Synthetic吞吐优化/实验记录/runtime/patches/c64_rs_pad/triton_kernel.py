import triton
import triton.language as tl
@triton.jit
def pack_kernel(x,p,h:tl.constexpr,w:tl.constexpr,n0:tl.constexpr,n1:tl.constexpr,n2:tl.constexpr,n3:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row=i//h;col=i%h;dest=row//w;local=row%w
    n=tl.where(dest==0,n0,tl.where(dest==1,n1,tl.where(dest==2,n2,n3)))
    off=tl.where(dest==0,0,tl.where(dest==1,n0,tl.where(dest==2,n0+n1,n0+n1+n2)))
    v=tl.load(x+(off+local)*h+col,(i<4*w*h)&(local<n),other=0)
    tl.store(p+i,v,i<4*w*h)
