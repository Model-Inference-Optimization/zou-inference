import triton
import triton.language as tl
H=4096;WIDTH=4224
@triton.jit
def pack_kernel(inp,packet,ROWS:tl.constexpr,H:tl.constexpr=4096,W:tl.constexpr=4224,B:tl.constexpr=128):
 row=tl.program_id(0);g=tl.program_id(1);c=g*B+tl.arange(0,B)
 v=tl.load(inp+row*H+c).to(tl.float32);scale=tl.maximum(tl.max(tl.abs(v),0)/127.,1.e-12)
 q=tl.floor(v/scale+0.5).to(tl.int8).to(tl.uint8,bitcast=True)
 tl.store(packet+row*W+c,q)
 sp=tl.cast(packet+row*W+H+g*4,tl.pointer_type(tl.float32));tl.store(sp,scale)
@triton.jit
def sum_kernel(received,out,N:tl.constexpr,H:tl.constexpr=4096,W:tl.constexpr=4224,B:tl.constexpr=512):
 x=tl.program_id(0)*B+tl.arange(0,B);valid=x<N*H;row=x//H;col=x%H;g=col//128;value=tl.full((B,),0,tl.float32)
 for src in tl.static_range(4):
  ptr=received+(src*N+row)*W
  q=tl.load(ptr+col,valid,0).to(tl.int8,bitcast=True).to(tl.float32)
  s=tl.load(tl.cast(ptr+H+g*4,tl.pointer_type(tl.float32)),valid,0)
  value+=q*s
 tl.store(out+x,value,valid)
def reduce_scatterv(comm,inp,out,received,counts,stream=None,packed=None):
 import torch
 stream=stream or torch.cuda.current_stream();rank=comm.rank;n=counts[rank];total=sum(counts);off=sum(counts[:rank]);assert packed is not None and inp.shape==(total,H) and packed.shape==(total,WIDTH) and received.shape==(4*n,WIDTH)
 if total:pack_kernel[(total,32)](inp,packed,total)
 received[rank*n:(rank+1)*n].copy_(packed[off:off+n])
 comm.group_start();offset=0
 for peer,c in enumerate(counts):
  if peer!=rank:
   if c:comm.send(packed[offset:offset+c],peer,stream)
   if n:comm.recv(received[peer*n:(peer+1)*n],peer,stream)
  offset+=c
 comm.group_end()
 if n:sum_kernel[(triton.cdiv(n*H,512),)](received,out,n)
