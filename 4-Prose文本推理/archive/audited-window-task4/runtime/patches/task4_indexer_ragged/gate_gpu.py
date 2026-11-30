#!/usr/bin/env python3
"""Exact GPU gate for pinned dense-indexer KV and Q fragment reuse kernels."""
from pathlib import Path
import argparse,ctypes,datetime,hashlib,json,os,statistics,subprocess,time
ROOT=Path(__file__).resolve().parent
TASK4=ROOT.parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');ap.add_argument('--output',required=True)
 ap.add_argument('--quick',action='store_true');args=ap.parse_args()
 physical=os.environ.get('CUDA_VISIBLE_DEVICES','')
 if not args.execute:raise SystemExit('Explicit --execute required')
 if physical not in ('4','5','6','7'):raise ValueError('Select one allowed physical GPU')
 pids=subprocess.check_output(['nvidia-smi','-i',physical,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
 if pids:raise RuntimeError('Selected GPU occupied; no service stopped')
 output=Path(args.output).resolve()
 if not output.is_relative_to(TASK4/'results')or output.exists():raise ValueError('Fresh task4/results path required')
 m=json.loads((ROOT/'manifest.json').read_text())
 for p,h in [(Path(m['upstream_header']),m['source_sha256']),(ROOT/'sm120_fp8_mqa_logits_kvreuse.cuh',m['candidate_sha256']),(ROOT/'sm120_fp8_mqa_logits_fragpair.cuh',m['fragpair_sha256'])]:
  if sha(p)!=h:raise RuntimeError('kernel source drift: '+str(p))
 cache=TASK4/'runtime/cache/indexer-gate'
 for key,suffix in [('TMPDIR','tmp'),('XDG_CACHE_HOME','xdg'),('CUDA_CACHE_PATH','cuda'),('DG_JIT_CACHE_DIR','deep_gemm'),('VLLM_CACHE_ROOT','vllm'),('TRITON_CACHE_DIR','triton')]:
  folder=cache/suffix;folder.mkdir(parents=True,exist_ok=True);os.environ[key]=str(folder)
 os.environ['TASK4_RUNTIME']='0';os.environ['PYTHONDONTWRITEBYTECODE']='1'
 shapes=[(4,1025),(64,8193)] if args.quick else [(3,1025),(64,8194),(129,16387),(384,65537),(512,65538),(512,131071)]
 rec={'schema':1,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'physical_gpu':physical,'sources':m,'cases':[],'status':'building','passed':False}
 def save():output.write_text(json.dumps(rec,indent=2)+'\n')
 save()
 try:
  libpath=ROOT/'gpu_launcher.so'
  cmd=['/usr/local/cuda/bin/nvcc','-shared','-Xcompiler=-fPIC','-O3','--threads=1',
       '-std=c++17','--expt-relaxed-constexpr','-gencode=arch=compute_120a,code=sm_120a',
       '-I'+m['upstream_include'],str(ROOT/'gpu_launcher.cu'),'-lcuda','-o',str(libpath)]
  begin=time.monotonic();p=subprocess.run(cmd,capture_output=True,text=True)
  log=ROOT/('gpu-build-'+output.stem+'.log');log.write_text(p.stdout+p.stderr)
  rec['build']={'command':cmd,'returncode':p.returncode,'seconds':time.monotonic()-begin,'log':str(log),'launcher_source_sha256':sha(ROOT/'gpu_launcher.cu')}
  save()
  if p.returncode:raise RuntimeError('CUDA build failed; see '+str(log))
  import torch
  torch.manual_seed(73121);torch.cuda.manual_seed_all(73121)
  if torch.cuda.get_device_capability()!=(12,0)or torch.cuda.get_device_properties(0).multi_processor_count!=188:raise RuntimeError('Expected SM120/188 SM')
  lib=ctypes.CDLL(str(libpath))
  lib.task4_last_error.restype=ctypes.c_char_p
  lib.task4_prepare.argtypes=[ctypes.c_void_p]*7+[ctypes.c_uint32]*5;lib.task4_prepare.restype=ctypes.c_void_p
  lib.task4_run.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_uint64];lib.task4_run.restype=ctypes.c_int
  lib.task4_destroy.argtypes=[ctypes.c_void_p]
  rec.update(status='GPU_running',library_sha256=sha(libpath));save()
  from vllm.third_party import deep_gemm as dg
  for rows,n in shapes:
   # Two independent KV ranges; unaligned starts, causal ends and empty first row.
   q=(torch.randn(rows,64,128,device='cuda')*.25).to(torch.float8_e4m3fn)
   kv=(torch.randn(n,128,device='cuda')*.25).to(torch.float8_e4m3fn)
   ks=torch.rand(n,device='cuda')*.5+.1
   w=torch.randn(rows,64,device='cuda')*.02
   first=rows//2
   starts=torch.cat([torch.full((first,),3),torch.full((rows-first,),n//2+1)]).to(device='cuda',dtype=torch.int32)
   ends=torch.cat([torch.linspace(n//2-127,n//2,first),torch.linspace(n-127,n,rows-first)]).to(device='cuda',dtype=torch.int32)
   ends[0]=starts[0]
   width=n;stride=(width+255)//256*256
   # BLOCK_Q=2 writes the padded final row for odd M in the pinned
   # upstream kernel too. Guard the actual tile allocation, not logical M.
   padded_rows=(rows+1)//2*2
   bufs=[torch.full((padded_rows+2,stride),-12345.25,device='cuda',dtype=torch.float32)for _ in range(3)]
   outs=[b[1:1+rows,:width]for b in bufs];handles=[]
   ptrs=[q,kv,ks,w,starts,ends]
   for out in outs:
    h=lib.task4_prepare(*[ctypes.c_void_p(x.data_ptr())for x in ptrs+[out]],rows,n,width,stride,1)
    if not h:raise RuntimeError(lib.task4_last_error().decode())
    handles.append(h)
   def run(i):
    e=lib.task4_run(handles[i],i,torch.cuda.current_stream().cuda_stream)
    if e:raise RuntimeError(lib.task4_last_error().decode())
   try:
    for i in range(3):run(i)
    torch.cuda.synchronize()
    mask=torch.arange(width,device='cuda')[None,:]<(ends-starts)[:,None]
    actual=dg.fp8_fp4_mqa_logits((q,None),(kv,ks),w,starts,ends,width,logits_dtype=torch.float32)
    torch.cuda.synchronize()
    upstream_ok=torch.equal(outs[0][mask],actual[mask])
    exact=[torch.equal(outs[0],out)for out in outs]
    guards=all(torch.all(b[[0,-1]]==-12345.25).item()for b in bufs)
    finite=all(torch.isfinite(out[mask]).all().item()for out in outs)
    untouched=all(torch.all(out[~mask]==-12345.25).item()for out in outs)
    case={'rows':rows,'kv_rows':n,'masked_logits':int(mask.sum()),'padded_output_rows':padded_rows,'upstream_storage_bytes':actual.untyped_storage().nbytes(),'upstream_stride':list(actual.stride()),'upstream_bitwise_reference':upstream_ok,'exact_vs_reference':exact,'guard_rows':guards,'invalid_columns_untouched':untouched,'finite':finite}
    case['passed']=bool(upstream_ok and all(exact) and guards and untouched and finite)
    rec['cases'].append(case);save()
    if not case['passed']:
     case['max_abs_vs_upstream']=float((outs[0][mask]-actual[mask]).abs().max())
     save();raise RuntimeError('Exact correctness failed; no timing claim')
    # Kernel-only CUDA event samples with identical launch geometry, alternating order.
    for _ in range(10):
     for i in range(3):run(i)
    torch.cuda.synchronize();samples=[[]for _ in range(3)]
    for group in range(8):
     for i in (range(3)if group%2==0 else reversed(range(3))):
      a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
      for _ in range(5):run(i)
      b.record();b.synchronize();samples[i].append(a.elapsed_time(b)/5)
    case['eager_samples_ms']=samples;case['eager_median_ms']=[statistics.median(x)for x in samples]
    graphs=[]
    for i in range(3):
     g=torch.cuda.CUDAGraph()
     with torch.cuda.graph(g):run(i)
     graphs.append(g)
    # Changed values and valid ranges after capture must be consumed by all kernels.
    q.copy_((torch.randn(rows,64,128,device='cuda')*.2).to(q.dtype));ends[1]=starts[1]+7
    for g in graphs:g.replay()
    torch.cuda.synchronize()
    mask=torch.arange(width,device='cuda')[None,:]<(ends-starts)[:,None]
    graph_exact=all(torch.equal(outs[0],out)for out in outs)
    actual=dg.fp8_fp4_mqa_logits((q,None),(kv,ks),w,starts,ends,width,logits_dtype=torch.float32)
    torch.cuda.synchronize()
    case['graph_changed_inputs_exact']=graph_exact and torch.equal(outs[0][mask],actual[mask])
    graph_samples=[[]for _ in range(3)]
    for group in range(8):
     for i in (range(3)if group%2==0 else reversed(range(3))):
      a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
      for _ in range(5):graphs[i].replay()
      b.record();b.synchronize();graph_samples[i].append(a.elapsed_time(b)/5)
    case['graph_samples_ms']=graph_samples;case['graph_median_ms']=[statistics.median(x)for x in graph_samples]
    case['passed'] &=case['graph_changed_inputs_exact']
    save();print(json.dumps(case),flush=True)
    if not case['passed']:raise RuntimeError('Graph exactness failed')
   finally:
    for h in handles:lib.task4_destroy(h)
   del actual,q,kv,ks,w,starts,ends,bufs,outs,mask
   torch.cuda.synchronize()
  rec.update(status='GPU_gate_passed',passed=True)
 except Exception as e:
  rec.update(status='failed',error_type=type(e).__name__,error=str(e));raise
 finally:save()
if __name__=='__main__':main()
