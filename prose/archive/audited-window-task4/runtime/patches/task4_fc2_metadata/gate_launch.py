"""FC2 static gate launcher; no import side effects or automatic installation."""
import cuda.bindings.driver as cuda
import cutlass,cutlass.cute as cute
from cutlass.cutlass_dsl import Int32
class Launch:
 def __init__(self,kernel,experts,source_m,source_tiles,hidden=4096,intermediate=2048,per_expert_global=False):
  self.kernel=kernel;self.E=experts;self.SM=source_m;self.ST=source_tiles
  self.rows=source_m*source_tiles;self.H=hidden;self.I=intermediate
  self.NT=intermediate//128;self.WT=hidden//256;self.GS=experts if per_expert_global else 1
  self.inter_words=self.rows*(intermediate+intermediate//32)//4
 @cute.jit
 def __call__(self,ip:cute.Pointer,wp:cute.Pointer,sp:cute.Pointer,op:cute.Pointer,
  tmp:cute.Pointer,twp:cute.Pointer,tep:cute.Pointer,tvp:cute.Pointer,ebp:cute.Pointer,
  alp:cute.Pointer,gsp:cute.Pointer,dp:cute.Pointer,mac:cutlass.Int32,stream:cuda.CUstream):
  x=cute.make_tensor(ip,cute.make_layout((self.inter_words,),stride=(1,)))
  w=cute.make_tensor(wp,cute.make_layout((self.E*self.WT*self.NT*4096,),stride=(1,)))
  sf=cute.make_tensor(sp,cute.make_layout((self.E*self.WT*self.NT*256,),stride=(1,)))
  out=cute.make_tensor(op,cute.make_layout((self.rows,self.H),stride=(self.H,1)))
  tm=cute.make_tensor(tmp,cute.make_layout((self.rows,),stride=(1,)))
  tw=cute.make_tensor(twp,cute.make_layout((self.rows,),stride=(1,)))
  te=cute.make_tensor(tep,cute.make_layout((self.ST*self.NT,),stride=(1,)))
  tv=cute.make_tensor(tvp,cute.make_layout((self.ST*self.NT,),stride=(1,)))
  eb=cute.make_tensor(ebp,cute.make_layout((self.E+1,),stride=(1,)))
  al=cute.make_tensor(alp,cute.make_layout((self.E,),stride=(1,)))
  gs=cute.make_tensor(gsp,cute.make_layout((self.GS,),stride=(1,)))
  d=cute.make_tensor(dp,cute.make_layout((1,),stride=(1,)))
  self.kernel(x,w,sf,out,tm,tw,te,tv,eb,al,gs,d,
   Int32(self.NT),Int32(self.WT),mac,Int32(self.rows),stream)
