import triton
import triton.language as tl
@triton.jit
def compact_kernel(src,out,W:tl.constexpr,H:tl.constexpr,N0:tl.constexpr,N1:tl.constexpr,N2:tl.constexpr,N3:tl.constexpr,B:tl.constexpr):
 x=tl.program_id(0)*B+tl.arange(0,B)
 row=x//H;col=x%H;total=N0+N1+N2+N3
 rank=tl.where(row<N0,0,tl.where(row<N0+N1,1,tl.where(row<N0+N1+N2,2,3)))
 base=tl.where(rank==0,0,tl.where(rank==1,N0,tl.where(rank==2,N0+N1,N0+N1+N2)))
 value=tl.load(src+(rank*W+row-base)*H+col,mask=row<total,other=0)
 tl.store(out+x,value,mask=row<total)
