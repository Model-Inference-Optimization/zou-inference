"""Compile actual CuTe reference/candidate offline; forbid driver initialization."""
from pathlib import Path
import hashlib,importlib,json,os,re,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
for key,value in dict(CUDA_VISIBLE_DEVICES="",TASK4_RUNTIME="0",CUTE_DSL_ARCH="sm_120a",CUTE_DSL_KEEP="ptx,cubin",CUTE_DSL_DUMP_DIR=str(ROOT/"artifacts"),CUTE_DSL_CACHE_DIR=str(ROOT/"cache/cute"),B12X_COMPILE_CACHE_DIR=str(ROOT/"cache/b12x"),TMPDIR=str(ROOT/"cache/tmp"),PYTHONDONTWRITEBYTECODE="1").items():os.environ[key]=value
for name in ("artifacts","cache/cute","cache/b12x","cache/tmp"):(ROOT/name).mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT.parent))
import cuda.bindings.driver as cuda
attempts=[]
def forbidden(*args,**kwargs):
 attempts.append("CUDA_driver_initialization")
 raise RuntimeError("CPU-only compile forbids CUDA driver initialization")
cuda.cuInit=forbidden
import torch
for name in ("current_device","get_device_properties","get_device_capability","set_device","is_available","device_count","synchronize"):
 def blocked(*args,_name=name,**kwargs):
  attempts.append(_name);raise RuntimeError("CPU-only forbids CUDA call: "+_name)
 setattr(torch.cuda,name,blocked)
import cutlass,cutlass.cute as cute
from b12x._lib.utils import make_ptr
from packed_fp8_transport_research.fused.source_quant_packet import SourceQuantPacket
from task4_packet_vector.producer import VectorQuantPacket
rows=[]
for label,cls in (("reference",SourceQuantPacket),("candidate",VectorQuantPacket)):
 for id_bytes in (4,8):
  before=set((ROOT/"artifacts").glob("*"))
  def fake(dtype,alignment=16):return make_ptr(dtype,16,cute.AddressSpace.gmem,assumed_align=alignment)
  start=time.monotonic()
  compiled=cute.compile(cls(4096,6,id_bytes),fake(cutlass.BFloat16),fake(cutlass.Uint8,1),fake(cutlass.Uint8,1),fake(cutlass.Uint8),cutlass.Int32(1),cuda.CUstream(0),no_jit_engine=True)
  paths=set((ROOT/"artifacts").glob("*"))-before
  record=dict(label=label,id_bytes=id_bytes,seconds=time.monotonic()-start,artifacts=[])
  for path in sorted(paths):
   target=ROOT/"artifacts"/(label+"-i"+str(id_bytes)+path.suffix)
   if target!=path:path.rename(target)
   entry=dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
   if target.suffix==".cubin":
    p=subprocess.run(["/usr/local/cuda/bin/cuobjdump","--dump-sass",str(target)],capture_output=True,text=True,check=True)
    sass=target.with_suffix(".sass");sass.write_text(p.stdout)
    q=subprocess.run(["/usr/local/cuda/bin/cuobjdump","--dump-resource-usage",str(target)],capture_output=True,text=True,check=True)
    target.with_suffix(".resources.txt").write_text(q.stdout)
    ops=re.findall(r"/\*[0-9a-f]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9.]+)",p.stdout)
    from collections import Counter
    entry.update(resources=q.stdout,opcodes=dict(Counter(ops)),sass_instructions=len(ops))
   record["artifacts"].append(entry)
  rows.append(record)
  print(json.dumps({k:v for k,v in record.items() if k!="artifacts"}),flush=True)
source_paths=[ROOT/"producer.py",Path(__import__("packed_fp8_transport_research.fused.source_quant_packet",fromlist=["x"]).__file__),Path(__import__("b12x._lib.intrinsics",fromlist=["x"]).__file__)]
result=dict(status="offline_compiled",source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},rows=rows,driver_init_attempts=attempts,GPU_launched=False,GPU_module_loaded=False,service_activated=False)
assert not attempts
(ROOT/"compile-cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
