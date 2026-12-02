"""Caller-owned, graph-safe streaming top512 candidate; no serving hook."""
from pathlib import Path
import ctypes,hashlib,json
ROOT=Path(__file__).resolve().parent
_LIB=None

def verify_sources():
 m=json.loads((ROOT/"manifest.json").read_text())
 for name,sha in m["sources"].items():
  if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=sha:raise RuntimeError("Source drift: "+name)
 return m

def library():
 global _LIB
 if _LIB is None:
  verify_sources();lib=ctypes.CDLL(str(ROOT/"streaming_score.so"))
  lib.task4_streaming_v3_error.restype=ctypes.c_char_p
  lib.task4_streaming_v3_score.argtypes=[ctypes.c_void_p]*9+[ctypes.c_uint32]*5+[ctypes.c_uint64]
  lib.task4_streaming_v3_score.restype=ctypes.c_int
  lib.task4_streaming_v3_merge.argtypes=[ctypes.c_void_p]*6+[ctypes.c_uint32]*3+[ctypes.c_uint64]
  lib.task4_streaming_v3_merge.restype=ctypes.c_int
  _LIB=lib
 return _LIB

class Workspace:
 """Owns all scratch and output. Not reentrant or safe across simultaneous streams.

 Create outside capture, use one workspace per in-flight call/stream. Output is
 overwritten by the next run; consume/copy it before reuse. No hidden global pool.
 The default256MiB scratch bound includes candidate values+IDs, row status, output.
 """
 def __init__(self,max_rows,max_width,*,device,chunk=4096,scratch_cap_bytes=256*1024*1024):
  import torch
  if torch.cuda.is_current_stream_capturing():raise RuntimeError("Create workspace outside capture")
  if chunk not in(2048,4096):raise ValueError("chunk must be2048 or4096")
  self.max_rows=int(max_rows);self.max_width=int(max_width);self.chunk=chunk
  if self.max_rows<1 or self.max_width<1:raise ValueError("positive workspace shape required")
  self.device=torch.device(device)
  if self.device.index is None:self.device=torch.device("cuda",torch.cuda.current_device())
  if self.device.type!="cuda"or torch.cuda.get_device_capability(self.device)!=(12,0):raise ValueError("SM120 CUDA required")
  self.splits=(self.max_width+3+chunk-1)//chunk;self.candidate_width=self.splits*512
  self.scratch_bytes=self.max_rows*(self.candidate_width*8+512*4+4)
  if self.scratch_bytes>int(scratch_cap_bytes):raise ValueError("workspace exceeds explicit scratch cap")
  self.values=torch.empty((self.max_rows,self.candidate_width),device=self.device,dtype=torch.float32)
  self.ids=torch.empty((self.max_rows,self.candidate_width),device=self.device,dtype=torch.int32)
  self.output=torch.empty((self.max_rows,512),device=self.device,dtype=torch.int32)
  self.status=torch.empty((self.max_rows,),device=self.device,dtype=torch.int32)
  self.lib=library()
 def run(self,q,kv,scales,weights,starts,ends,max_width):
  import torch
  m,n=int(q.shape[0]),int(kv.shape[0]);max_width=int(max_width)
  if tuple(q.shape)!=(m,64,128)or tuple(kv.shape)!=(n,128):raise ValueError("64heads128dim required")
  if q.dtype!=torch.float8_e4m3fn or kv.dtype!=torch.float8_e4m3fn:raise TypeError("FP8e4m3fn required")
  if tuple(weights.shape)!=(m,64)or tuple(scales.shape)!=(n,)or tuple(starts.shape)!=(m,)or tuple(ends.shape)!=(m,):raise ValueError("aux shape")
  if scales.dtype!=torch.float32 or weights.dtype!=torch.float32 or starts.dtype!=torch.int32 or ends.dtype!=torch.int32:raise TypeError("aux dtype")
  ts=[q,kv,scales,weights,starts,ends]
  if not all(t.is_cuda and t.device==self.device and t.is_contiguous()for t in ts):raise ValueError("same contiguous CUDA device required")
  if not(0<m<=self.max_rows and n>0 and 0<max_width<=self.max_width):raise ValueError("workspace shape overflow")
  if torch.cuda.current_device()!=self.device.index:raise ValueError("current CUDA device differs")
  # Workspace uses a fixed split count, allowing changed starts/ends under replay.
  # Caller guarantees0<=end-start<=max_width; arbitrary invalid device bounds are
  # marked in status rather than copied to the host during this operator.
  self.status[:m].zero_();stream=torch.cuda.current_stream(self.device).cuda_stream
  e=self.lib.task4_streaming_v3_score(*[t.data_ptr()for t in ts+[self.values,self.ids,self.status]],m,n,self.splits,self.chunk,max_width,stream)
  if e:raise RuntimeError(self.lib.task4_streaming_v3_error().decode())
  e=self.lib.task4_streaming_v3_merge(*[t.data_ptr()for t in[self.values,self.ids,starts,ends,self.output,self.status]],m,n,self.splits,stream)
  if e:raise RuntimeError(self.lib.task4_streaming_v3_error().decode())
  return self.output[:m]

def score_topk(q,kv,scales,weights,starts,ends,max_width,*,workspace=None,chunk=4096):
 """Convenience allocation path. Pass a prebuilt workspace for graph/reuse.

 Output order and tied-cutoff IDs may differ from the original selector. Values
 strictly above the global cutoff are all retained, with any needed tied IDs.
 status bits:1 nonfinite computed score,2 invalid bounds,4 wrong selected count.
 Nonzero status is an invalid result; this candidate does not hide a host fallback.
 """
 if workspace is None:workspace=Workspace(q.shape[0],max_width,device=q.device,chunk=chunk)
 return workspace.run(q,kv,scales,weights,starts,ends,max_width)
