"""Inert CPU checks for nativeguardmetadata, streamdevice, and launchfailures."""
import contextlib,importlib.util,json,pathlib,sys,types,hashlib
ROOT=pathlib.Path("/home/zoujiarui/aiinfra/task4");P=pathlib.Path(__file__).parent
spec=importlib.util.spec_from_file_location("guarded",P/"integration.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
checks={};m.verify();checks["source_library_pins"]=True;calls=[];events=[];capture=False;capability=(12,0)
class Device:
 type="cuda"
 def __hash__(self):return 1
 def __eq__(self,other):return isinstance(other,Device)
class Tensor:
 def __init__(self,shape,dtype,pointer,contiguous=True):self.shape=shape;self.dtype=dtype;self.pointer=pointer;self.ndim=len(shape);self.device=Device();self.contiguous=contiguous
 def numel(self):
  n=1
  for x in self.shape:n*=x
  return n
 def is_contiguous(self):return self.contiguous
 def untyped_storage(self):return self
 def data_ptr(self):return self.pointer
 def stride(self,i):return self.shape[1] if len(self.shape)>1 else 1
@contextlib.contextmanager
def device_context(device):
 events.append("device-enter")
 try:yield
 finally:events.append("device-exit")
def capture_check():events.append("capture-check");return capture
fake=types.ModuleType("torch");fake.bfloat16="bf16";fake.uint8="u8";fake.int64="i64";fake.float32="f32";fake.compiler=types.SimpleNamespace(is_compiling=lambda:False);fake.cuda=types.SimpleNamespace(device=device_context,is_current_stream_capturing=capture_check,get_device_capability=lambda device:capability)
class Engine:
 fail=False
 def apply(self,*args):
  calls.append(args)
  if self.fail:raise RuntimeError("CUDAfailurefixture")
  return args[0]
engine=Engine();m.engine=lambda:engine;prior=sys.modules.get("torch");sys.modules["torch"]=fake

def tensors(rows=17):return [Tensor((rows,64,512),"bf16",16),Tensor((rows,512),"bf16",32),Tensor((2,256*584),"u8",48),Tensor((max(0,rows-3),),"i64",64),Tensor((rows,),"i64",80),Tensor((327680,64),"f32",96)]
try:
 for rows in [0,1,17,1023,1024,8576]:
  t=tensors(rows);before=len(calls);result=m.apply(*t,1e-6,256);assert result is t[0] and len(calls)==before+bool(rows)
 checks["shape_zero_and_dispatch_boundary_metadata"]=True
 checks["capture_check_inside_selected_device"]=events[:3]==["device-enter","capture-check","device-exit"]
 cases=[("slots_alias_Q",3,"pointer",16),("positions_alias_cache",4,"pointer",48),("unaligned_Q",0,"pointer",17),("unaligned_phase",5,"pointer",97),("wrong_cachebytes",2,"shape",(2,256*583)),("empty_phase",5,"shape",(0,64)),("native_rows_overflow",0,"shape",((1<<31),64,512)),("noncontiguous_slots",3,"contiguous",False),("badKVdtype",1,"dtype","f32")]
 for label,i,attribute,value in cases:
  t=tensors();setattr(t[i],attribute,value);before=len(calls)
  try:m.apply(*t,1e-6,256);checks[label+"_rejected"]=False
  except ValueError:checks[label+"_rejected"]=len(calls)==before
 for label,eps,block in [("epsilon_nan",float("nan"),256),("epsilon_zero",0,256),("block_zero",1e-6,0),("block_fraction",1e-6,256.5),("block_bool",1e-6,True),("block_overflow",1e-6,1<<31)]:
  before=len(calls)
  try:m.apply(*tensors(),eps,block);checks[label+"_rejected"]=False
  except ValueError:checks[label+"_rejected"]=len(calls)==before
 capture=True;before=len(calls)
 try:m.apply(*tensors(),1e-6,256);checks["capture_rejected_beforelaunch"]=False
 except RuntimeError:checks["capture_rejected_beforelaunch"]=len(calls)==before
 capture=False;capability=(9,0)
 try:m.apply(*tensors(),1e-6,256);checks["uncompiled_arch_rejected"]=False
 except ValueError:checks["uncompiled_arch_rejected"]=True
 capability=(12,0);engine.fail=True
 try:m.apply(*tensors(),1e-6,256);checks["CUDAfailure_not_masked_asfallback"]=False
 except RuntimeError as exc:checks["CUDAfailure_not_masked_asfallback"]=str(exc)=="CUDAfailurefixture"
finally:
 if prior is None:sys.modules.pop("torch",None)
 else:sys.modules["torch"]=prior
checks["no_torch_or_CUDA_loaded"]="torch" not in sys.modules
assert all(checks.values()),checks
result=dict(passed=True,checks=checks,GPU_executed=False,library_loaded=False,numerical_qualified=False,model_qualified=False)
(P/"cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
