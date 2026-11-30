"""Offline SM120 compile, explicit target, CUDA hidden; never launches a kernel."""
import json,os
from pathlib import Path
r=Path(__file__).resolve().parent
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["TRITON_CACHE_DIR"]=str(r/"cpu_compile_cache")
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from kernel import _querygroup
sig={n:t for n,t in zip(_querygroup.arg_names[:13],
    ["*bf16","*u8","*u8","*i32","*i32","*i32","*i32","*i32","*i32","*i1","*fp32","*bf16","*fp32"])}
const=dict(NUM_DECODE=7,Q_T=32768,Q_H=512,O_T=32768,O_H=512,
    MAIN_BT_S=520,EXTRA_BT_S=520,MAIN_PAGE=256,EXTRA_PAGE=2,
    MAIN_STRIDE=149504,EXTRA_STRIDE=1168,SM_SCALE=512**-0.5,
    WINDOW=128,COMPRESS=128,QGROUP=4,H_GROUP=16,HEADS=64,BN=16,WRITE_LSE=True)
compiled=triton.compile(ASTSource(_querygroup,signature=sig,constexprs=const),
    target=GPUTarget("cuda",120,32),options={"num_warps":8,"num_stages":1})
result={"compiled":True,"gpu_executed":False,"target":"sm120",
        "metadata":compiled.metadata._asdict(),"kernel_hash":compiled.hash}
(r/"offline-compile.json").write_text(json.dumps(result,indent=2,default=str)+"\n")
print(json.dumps(result,indent=2,default=str))
