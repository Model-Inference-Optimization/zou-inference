from pathlib import Path
import ctypes,json,time,statistics,random,subprocess
import torch
P=Path(__file__).resolve().parent
assert torch.cuda.device_count()==1
lib=ctypes.CDLL(str(P/'bench_v2.so'))
op=lib.task3_reduce
op.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint,ctypes.c_uint,ctypes.c_void_p,ctypes.c_int,ctypes.c_float,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int]
op.restype=ctypes.c_int
torch.manual_seed(20261116)
def launch(v,w,d,m,n,c=None,alpha=None):
 rc=op(v,w.shape[0],d.data_ptr(),w.data_ptr(),m,n,0 if c is None else c.data_ptr(),int(alpha is not None),1.0 if alpha is None else alpha,torch.cuda.current_stream().cuda_stream,d.stride(0),d.stride(1),n if c is None else c.stride(0),1 if c is None else c.stride(1))
 assert rc==0,rc
def timing(v,w,d,m,n,c=None,alpha=None):
 for i in range(8):launch(v,w,d,m,n,c,alpha)
 torch.cuda.synchronize()
 g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):
  for i in range(40):launch(v,w,d,m,n,c,alpha)
 samples=[]
 for k in range(5):
  a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
  a.record();g.replay();b.record();b.synchronize()
  samples.append(a.elapsed_time(b)*1000/40)
 return statistics.median(samples)
records=[]
for split,m,n in [(2,m,n) for m in [32,80,160] for n in [4096,8192,32768]]+[(4,80,1536),(4,160,4096)]:
 w=torch.randn((split,m*n),device='cuda',dtype=torch.float32)
 d=torch.full((m,n),-99.,device='cuda',dtype=torch.bfloat16)
 ref=torch.empty_like(d)
 launch(0,w,ref,m,n)
 row={'split':split,'m':m,'n':n,'exact':{},'us':{}}
 for v in [4,5]:
  d.fill_(-99.);launch(v,w,d,m,n)
  row['exact'][str(v)]=torch.equal(ref,d)
  assert row['exact'][str(v)],row
 for v in random.Random(m+n).sample([0,4,5],3):row['us'][str(v)]=timing(v,w,d,m,n)
 records.append(row)
 print(json.dumps(row),flush=True)
# Non-contiguous outputs, optional C/alpha, odd sizes, unaligned output: exact fallback.
guards=[]
for m,n,transposed,odd_offset in [(7,129,False,False),(17,1024,False,False),(5,4096,True,False),(3,1536,False,True)]:
 for split in [2,4,8]:
  for residual in [False,True]:
   w=torch.randn((split,m*n),device='cuda')
   shape=(n,m) if transposed else (m,n)
   storage=torch.full((m*n+20,),-71.,device='cuda',dtype=torch.bfloat16)
   start=3 if odd_offset else 4
   d=storage[start:start+m*n].view(shape)
   if transposed:d=d.t()
   ref=torch.empty_strided(d.shape,d.stride(),dtype=d.dtype,device=d.device)
   c=torch.randn_like(d) if residual else None
   alpha=.625 if residual else None
   launch(0,w,ref,m,n,c,alpha)
   for v in [4,5]:
    launch(v,w,d,m,n,c,alpha)
    assert torch.equal(ref,d),(m,n,split,residual,v)
    assert torch.all(storage[:start]==-71.) and torch.all(storage[start+m*n:]==-71.)
   guards.append({'m':m,'n':n,'split':split,'residual':residual,'strides':d.stride(),'passed':True})
transposed=[]
for split,m,n in [(2,m,n) for m in [32,80,160] for n in [1024,4096,8192,32768]]:
 w=torch.randn((split,m*n),device='cuda')
 ref=torch.empty((n,m),device='cuda',dtype=torch.bfloat16).t()
 d=torch.empty_like(ref)
 launch(0,w,ref,m,n)
 row={'split':split,'m':m,'n':n,'strides':d.stride(),'exact':{},'us':{}}
 for v in [4,5]:
  launch(v,w,d,m,n)
  row['exact'][str(v)]=torch.equal(ref,d)
  assert row['exact'][str(v)],row
 for v in random.Random(m+n).sample([0,4,5],3):row['us'][str(v)]=timing(v,w,d,m,n)
 transposed.append(row)
 print('TRANSPOSE',json.dumps(row),flush=True)
summary={'transposed':transposed,'operator_gate':True,'full_model_qualified':False,'records':records,'guard_cases':guards,'GPU_physical':4,'timing':'CUDA Graph repeated independent reducers, no GEMM predecessor; not full-model or PDL critical path'}
(P/'operator-v2-results.json').write_text(json.dumps(summary,indent=2)+'\n')
print('GATE_PASS',len(records),'TIMINGS',len(guards),'GUARDS',flush=True)
