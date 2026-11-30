"""Predicated FC2 epilogue stores; no CUDA initialization or installation."""
import cutlass
from cutlass import Int32,Int64,Float32
from cutlass.cutlass_dsl import T,dsl_user_op
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
@dsl_user_op
def store_scaled_bf16x2(addr:Int64,x:Float32,y:Float32,valid:Int32,*,loc=None,ip=None):
    llvm.inline_asm(None,[Int64(addr).ir_value(loc=loc,ip=ip),Float32(x).ir_value(loc=loc,ip=ip),Float32(y).ir_value(loc=loc,ip=ip),Int32(valid).ir_value(loc=loc,ip=ip)],
      "{ .reg .pred p; .reg .b32 b; setp.ne.s32 p,$3,0; cvt.rn.satfinite.bf16x2.f32 b,$2,$1; @p st.global.u32 [$0],b; }",
      "l,f,f,r",has_side_effects=True,is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT,loc=loc,ip=ip)
@dsl_user_op
def add_scaled_bf16x2(addr:Int64,x:Float32,y:Float32,valid:Int32,*,loc=None,ip=None):
    llvm.inline_asm(None,[Int64(addr).ir_value(loc=loc,ip=ip),Float32(x).ir_value(loc=loc,ip=ip),Float32(y).ir_value(loc=loc,ip=ip),Int32(valid).ir_value(loc=loc,ip=ip)],
      "{ .reg .pred p; .reg .b32 b; setp.ne.s32 p,$3,0; cvt.rn.satfinite.bf16x2.f32 b,$2,$1; @p red.relaxed.gpu.global.add.noftz.bf16x2 [$0],b; }",
      "l,f,f,r",has_side_effects=True,is_align_stack=False,asm_dialect=llvm.AsmDialect.AD_ATT,loc=loc,ip=ip)
