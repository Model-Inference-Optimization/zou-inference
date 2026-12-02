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
  lib.task4_streaming_v2_error.restype=ctypes.c_char_p
  lib.task4_streaming_v2_score.argtypes=[ctypes.c_void_p]*10+[ctypes.c_uint32]*5+[ctypes.c_uint64]
  lib.task4_streaming_v2_score.restype=ctypes.c_int
  lib.task4_streaming_v2_gather.argtypes=[ctypes.c_void_p]*3+[ctypes.c_uint32]*2+[ctypes.c_uint64]
  lib.task4_streaming_v2_gather.restype=ctypes.c_int
  lib.task4_streaming_v2_detect.argtypes=[ctypes.c_void_p]*9+[ctypes.c_uint32]*3+[ctypes.c_uint64]
  lib.task4_streaming_v2_detect.restype=ctypes.c_int
  _LIB=lib
 return _LIB

def score_topk(q,kv,scales,weights,starts,ends,max_width,*,reference,chunk=4096,return_candidates=False):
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
 if tuple(starts.shape)!=(m,) or tuple(ends.shape)!=(m,):raise ValueError('row bounds shape')
 if torch.cuda.is_current_stream_capturing():raise RuntimeError('Strict fallback currently requires host flags synchronization; graph capture not supported')
 # Each row starts on the current score kernel four-key aligned boundary.
 # Its visible row is at most max_width, adding at most3 leading keys.
 splits=(max_width+3+chunk-1)//chunk;candidate_width=splits*512
 values=torch.empty((m,candidate_width),device=q.device,dtype=torch.float32)
 ids=torch.empty((m,candidate_width),device=q.device,dtype=torch.int32)
 discarded=torch.empty((m,splits),device=q.device,dtype=torch.float32)
 exceptions=torch.empty((m,splits),device=q.device,dtype=torch.int32)
 lib=library();stream=torch.cuda.current_stream(q.device).cuda_stream
 e=lib.task4_streaming_v2_score(*[x.data_ptr()for x in ts+[values,ids,discarded,exceptions]],m,n,splits,chunk,0,stream)
 if e:raise RuntimeError(lib.task4_streaming_v2_error().decode())
 zero=torch.zeros(m,device=q.device,dtype=torch.int32)
 lengths=torch.full((m,),candidate_width,device=q.device,dtype=torch.int32)
 selected=torch.empty((m,512),device=q.device,dtype=torch.int32)
 ops.top_k_per_row_prefill(values,zero,lengths,selected,m,values.stride(0),1,512)
 output=torch.empty_like(selected)
 e=lib.task4_streaming_v2_gather(selected.data_ptr(),ids.data_ptr(),output.data_ptr(),m,candidate_width,stream)
 if e:raise RuntimeError(lib.task4_streaming_v2_error().decode())
 flags=torch.empty((m,),device=q.device,dtype=torch.int32)
 e=lib.task4_streaming_v2_detect(*[x.data_ptr()for x in [values,ids,discarded,exceptions,selected,starts,ends,flags,output]],m,splits,n,stream)
 if e:raise RuntimeError(lib.task4_streaming_v2_error().decode())
 # This synchronization is explicit and INCLUDED in complete operator timings.
 # It enables exact reference fallback without always allocating dense scratch.
 host_flags=flags.cpu().tolist()
 bad_rows=[i for i,f in enumerate(host_flags)if f]
 if bad_rows:
  idx=torch.tensor(bad_rows,device=q.device,dtype=torch.int64)
  qf=q.index_select(0,idx);wf=weights.index_select(0,idx)
  sf=starts.index_select(0,idx);ef=ends.index_select(0,idx)
  dense=reference((qf,None),(kv,scales),wf,sf,ef,max_width,logits_dtype=torch.float32)
  zero_f=torch.zeros_like(sf);length_f=ef-sf
  fixed=torch.empty((len(bad_rows),512),device=q.device,dtype=torch.int32)
  ops.top_k_per_row_prefill(dense,zero_f,length_f,fixed,len(bad_rows),dense.stride(0),1,512)
  output.index_copy_(0,idx,fixed)
 diagnostics=dict(fallback_rows=bad_rows,flags=host_flags,rows=m,splits=splits,chunk=chunk,
   host_sync=True,graph_capturable=False,tie_protocol='fallback on score-boundary ambiguity or nonfinite input/score',
   index_order='unordered top512; original operation used for every ambiguous row')
 if return_candidates:return output,values,ids,diagnostics
 return output

