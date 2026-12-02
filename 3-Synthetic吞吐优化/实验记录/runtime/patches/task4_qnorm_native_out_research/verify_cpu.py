"""Source/pointer/ABI checks using inert tensors; no CUDA or torch import."""
import ast,contextlib,hashlib,importlib.util,json,pathlib,sys,types
ROOT=pathlib.Path("/home/zoujiarui/aiinfra/task4");P=pathlib.Path(__file__).parent
sp=importlib.util.spec_from_file_location("native_inert",P/"integration.py");m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);checks={}
proof=m.verify();checks["all_native_source_library_pins"]=bool(proof["sources"])
source=(P/"upstream.cu").read_text().splitlines();body="\n".join(source[96:786]);body=body.replace("scalar_t_in const* __restrict__ q_in","scalar_t_in const* q_in").replace("scalar_t_in* __restrict__ q_out","scalar_t_in* q_out")
new=(P/"native_inplace.cu").read_text();section=new[new.index("constexpr int kHeadDim"):new.index("\n} }\nextern")];checks["native_math_only_Q_restrict_change"]=section.rstrip()==body.rstrip();checks["no_output_new_empty"]="new_empty" not in new
calls=[]
class Device:
 type="cuda"
 def __eq__(self,other):return isinstance(other,Device)
 def __hash__(self):return 1
class Tensor:
 def __init__(self,shape,dtype,pointer,contiguous=True):self.shape=shape;self.dtype=dtype;self.pointer=pointer;self.device=Device();self.ndim=len(shape);self.contiguous=contiguous
 def is_contiguous(self):return self.contiguous
 def numel(self):
  n=1
  for x in self.shape:n*=x
  return n
 def untyped_storage(self):return self
 def data_ptr(self):return self.pointer
 def stride(self,axis):return self.shape[1] if len(self.shape)>1 else 1
fake=types.ModuleType("torch");fake.bfloat16="bf16";fake.uint8="u8";fake.int64="i64";fake.float32="f32";fake.compiler=types.SimpleNamespace(is_compiling=lambda:False);fake.cuda=types.SimpleNamespace(is_current_stream_capturing=lambda:False,device=lambda d:contextlib.nullcontext(),current_stream=lambda d:types.SimpleNamespace(cuda_stream=1234))
class Lib:
 def task4_qnorm_native_inplace(self,*args):calls.append(args);return 0
m.load=lambda:Lib();original=sys.modules.get("torch");sys.modules["torch"]=fake
try:
 for rows in [0,1,17,128,1023,1024,4288,8576]:
  tensors=[Tensor((rows,64,512),"bf16",1),Tensor((rows,512),"bf16",2),Tensor((36,256*584),"u8",3),Tensor((max(0,rows-3),),"i64",4),Tensor((rows,),"i64",5),Tensor((327680,64),"f32",6)]
  count=len(calls);out=m.apply(*tensors,1e-6,256);assert out is tensors[0]
  if rows:assert calls[-1][:6]==(1,2,3,4,5,6) and calls[-1][6:10]==(rows,max(0,rows-3),256,256*584) and calls[-1][-1]==1234
  else:assert len(calls)==count
 checks["inert_pointer_shape_stream_matrix"]=True
 for label,index,attribute,value in [("noncontiguous",0,"contiguous",False),("heads63",0,"shape",(1,63,512)),("dtype",1,"dtype","fp32"),("positions",4,"shape",(2,)),("slot_overrun",3,"shape",(3,)),("storage_alias",1,"pointer",1)]:
  t=[Tensor((1,64,512),"bf16",1),Tensor((1,512),"bf16",2),Tensor((2,256*584),"u8",3),Tensor((1,),"i64",4),Tensor((1,),"i64",5),Tensor((327680,64),"f32",6)];setattr(t[index],attribute,value);count=len(calls)
  try:m.apply(*t,1e-6,256);checks["guard_"+label]=False
  except ValueError:checks["guard_"+label]=len(calls)==count
finally:
 if original is None:sys.modules.pop("torch",None)
 else:sys.modules["torch"]=original
checks["no_real_torch_CUDA_import"]="torch" not in sys.modules and "triton" not in sys.modules
assert all(checks.values()),checks
result=dict(passed=True,checks=checks,CPU_compiled=True,GPU_executed=False,library_loaded=False,numerical_qualified=False,formal_performance_claim=None)
(P/"cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
