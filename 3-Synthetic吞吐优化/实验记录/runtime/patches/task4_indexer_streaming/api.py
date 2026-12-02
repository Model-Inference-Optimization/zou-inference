"""Isolated streaming score/top512 API. No automatic model patch."""
from pathlib import Path
import ctypes,hashlib,json
ROOT=Path(__file__).resolve().parent
_LIB=None

def verify_sources():
 m=json.loads((ROOT/'manifest.json').read_text())
 for name,sha in m['sources'].items():
  if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=sha:raise RuntimeError('Source drift: '+name)
 return m

def library():
 global _LIB
 if _LIB is None:
  verify_sources();lib=ctypes.CDLL(str(ROOT/'streaming_score.so'))
  lib.task4_streaming_error.restype=ctypes.c_char_p
  lib.task4_streaming_score.argtypes=[ctypes.c_void_p]*8+[ctypes.c_uint32]*5+[ctypes.c_uint64]
  lib.task4_streaming_score.restype=ctypes.c_int
  lib.task4_streaming_gather.argtypes=[ctypes.c_void_p]*3+[ctypes.c_uint32]*2+[ctypes.c_uint64]
  lib.task4_streaming_gather.restype=ctypes.c_int
  _LIB=lib
 return _LIB

def score_topk(q,kv,scales,weights,starts,ends,max_width,*,chunk=4096,return_candidates=False):
 import torch
 from vllm import _custom_ops as ops
 m,n=int(q.shape[0]),int(kv.shape[0]);max_width=int(max_width)
 if chunk not in (2048,4096):raise ValueError('chunk must be2048 or4096')
 if q.dtype!=torch.float8_e4m3fn or kv.dtype!=torch.float8_e4m3fn:raise TypeError('Current FP8 only')
 if tuple(q.shape)!=(m,64,128) or tuple(kv.shape)!=(n,128):raise ValueError('64heads128dim required')
 if tuple(weights.shape)!=(m,64) or tuple(scales.shape)!=(n,):raise ValueError('aux shape')
 if scales.dtype!=torch.float32 or weights.dtype!=torch.float32 or starts.dtype!=torch.int32 or ends.dtype!=torch.int32:raise TypeError('aux dtype')
 ts=[q,kv,scales,weights,starts,ends]
 if not all(t.is_cuda and t.device==q.device and t.is_contiguous() for t in ts):raise ValueError('same contiguous CUDA device required')
 if torch.cuda.get_device_capability(q.device)!=(12,0):raise ValueError('SM120 only')
 if m<1 or n<1 or max_width<1:raise ValueError('positive shapes required')
 # Each row starts on the current score kernel four-key aligned boundary.
 # Its visible row is at most max_width, adding at most3 leading keys.
 splits=(max_width+3+chunk-1)//chunk;candidate_width=splits*512
 values=torch.empty((m,candidate_width),device=q.device,dtype=torch.float32)
 ids=torch.empty((m,candidate_width),device=q.device,dtype=torch.int32)
 lib=library();stream=torch.cuda.current_stream(q.device).cuda_stream
 e=lib.task4_streaming_score(*[x.data_ptr()for x in ts+[values,ids]],m,n,splits,chunk,0,stream)
 if e:raise RuntimeError(lib.task4_streaming_error().decode())
 zero=torch.zeros(m,device=q.device,dtype=torch.int32)
 lengths=torch.full((m,),candidate_width,device=q.device,dtype=torch.int32)
 selected=torch.empty((m,512),device=q.device,dtype=torch.int32)
 ops.top_k_per_row_prefill(values,zero,lengths,selected,m,values.stride(0),1,512)
 output=torch.empty_like(selected)
 e=lib.task4_streaming_gather(selected.data_ptr(),ids.data_ptr(),output.data_ptr(),m,candidate_width,stream)
 if e:raise RuntimeError(lib.task4_streaming_error().decode())
 if return_candidates:return output,values,ids
 return output
