"""Static-shape FC1 gate adapter with unequal multi-tile experts."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32

class Launch:
    def __init__(self,kernel,experts,source_m,hidden=4096,intermediate=2048,source_tiles=None):
        self.kernel=kernel
        self.E=experts
        self.source_tiles=experts if source_tiles is None else int(source_tiles)
        self.rows=self.source_tiles*source_m
        self.H=hidden
        self.I=intermediate
        self.NT=intermediate//128
        self.KT=hidden//128
        self.WT=2*intermediate//256
        self.inter_words=self.rows*(intermediate+intermediate//32)//4
    @cute.jit
    def __call__(self,ap:cute.Pointer,sp:cute.Pointer,wp:cute.Pointer,wsp:cute.Pointer,
        op:cute.Pointer,tmp:cute.Pointer,twp:cute.Pointer,tep:cute.Pointer,tvp:cute.Pointer,
        ebp:cute.Pointer,alp:cute.Pointer,gsp:cute.Pointer,dp:cute.Pointer,
        mac:cutlass.Int32,stream:cuda.CUstream):
        a=cute.make_tensor(ap,cute.make_layout((self.rows*self.H,),stride=(1,)))
        sf=cute.make_tensor(sp,cute.make_layout((self.rows*self.H//32,),stride=(1,)))
        w=cute.make_tensor(wp,cute.make_layout((self.E*self.WT*self.KT*4096,),stride=(1,)))
        wsf=cute.make_tensor(wsp,cute.make_layout((self.E*self.WT*self.KT*256,),stride=(1,)))
        out=cute.make_tensor(op,cute.make_layout((self.inter_words,),stride=(1,)))
        tm=cute.make_tensor(tmp,cute.make_layout((self.rows,),stride=(1,)))
        tw=cute.make_tensor(twp,cute.make_layout((self.rows,),stride=(1,)))
        te=cute.make_tensor(tep,cute.make_layout((self.source_tiles*self.NT,),stride=(1,)))
        tv=cute.make_tensor(tvp,cute.make_layout((self.source_tiles*self.NT,),stride=(1,)))
        eb=cute.make_tensor(ebp,cute.make_layout((self.E+1,),stride=(1,)))
        al=cute.make_tensor(alp,cute.make_layout((self.E,),stride=(1,)))
        gs=cute.make_tensor(gsp,cute.make_layout((1,),stride=(1,)))
        d=cute.make_tensor(dp,cute.make_layout((1,),stride=(1,)))
        self.kernel(a,sf,w,wsf,out,tm,tw,te,tv,eb,al,gs,d,d,
            Int32(self.KT),Int32(self.NT),Int32(self.WT),mac,stream)
