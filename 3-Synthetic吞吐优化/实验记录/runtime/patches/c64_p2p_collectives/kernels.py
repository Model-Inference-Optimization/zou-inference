"""Standalone direct peer communication. No automatic model patching."""
import triton
import triton.language as tl
@triton.jit
def sum4_kernel(src,out,N:tl.constexpr,B:tl.constexpr):
 x=tl.program_id(0)*B+tl.arange(0,B);m=x<N
 a=tl.load(src+x,m,0).to(tl.float32);b=tl.load(src+N+x,m,0).to(tl.float32)
 c=tl.load(src+2*N+x,m,0).to(tl.float32);d=tl.load(src+3*N+x,m,0).to(tl.float32)
 tl.store(out+x,((a+b)+c)+d,m)
def allgatherv(comm,inp,out,counts,stream=None):
 import torch
 stream=stream or torch.cuda.current_stream();rank=comm.rank
 off=sum(counts[:rank]);out[off:off+counts[rank]].copy_(inp)
 comm.group_start()
 offset=0
 for peer,n in enumerate(counts):
  if peer!=rank:
   if counts[rank]:comm.send(inp,peer,stream)
   if n:comm.recv(out[offset:offset+n],peer,stream)
  offset+=n
 comm.group_end()
def reduce_scatterv(comm,inp,out,received,counts,stream=None):
 import torch
 stream=stream or torch.cuda.current_stream();rank=comm.rank;n=counts[rank];off=sum(counts[:rank])
 # One fixed private contribution slot per source, including local source.
 received[rank*n:(rank+1)*n].copy_(inp[off:off+n])
 comm.group_start();offset=0
 for peer,c in enumerate(counts):
  if peer!=rank:
   if c:comm.send(inp[offset:offset+c],peer,stream)
   if n:comm.recv(received[peer*n:(peer+1)*n],peer,stream)
  offset+=c
 comm.group_end()
 if out.numel()==0:return
 sum4_kernel[(triton.cdiv(out.numel(),1024),)](received,out,out.numel(),B=1024)
