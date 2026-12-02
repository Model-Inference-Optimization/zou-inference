"""Root-only serialized GPU gate. Defaults to a CPU plan."""
from pathlib import Path
import argparse,ctypes,json,os,statistics,subprocess,sys,time
ROOT=Path(__file__).resolve().parent;TASK4=ROOT.parents[2]
CASES=[(5,2049),(17,8195),(129,32771)]

def main():
 p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');p.add_argument('--gpu',type=int,choices=range(4,8),default=4);p.add_argument('--output',type=Path);p.add_argument('--quick',action='store_true');a=p.parse_args()
 if not a.execute:print(json.dumps(dict(status='not_executed',cases=CASES,changes='exact current FP8 score into bounded chunk/local512 candidates',GPU=False)));return
 if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu):raise RuntimeError('matching single allowed GPU required')
 if not a.output or a.output.exists()or not a.output.resolve().is_relative_to(TASK4/'results'):raise RuntimeError('fresh task4/results path required')
 busy=subprocess.check_output(['nvidia-smi','-i','4,5,6,7','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
 if busy:raise RuntimeError('GPU allocation occupied; no service signalled')
 a.output.mkdir(parents=True);sys.path.insert(0,str(ROOT.parent));os.environ['TASK4_RUNTIME']='0'
 for env,name in [('XDG_CACHE_HOME','xdg'),('TMPDIR','tmp'),('TORCH_EXTENSIONS_DIR','torch'),('TRITON_CACHE_DIR','triton'),('CUDA_CACHE_PATH','cuda')]:
  d=TASK4/'runtime/cache/indexer-streaming-v2-gate'/name;d.mkdir(parents=True,exist_ok=True);os.environ[env]=str(d)
 import torch
 from vllm import _custom_ops as ops
 from vllm.utils.deep_gemm import fp8_fp4_mqa_logits
 from task4_indexer_ragged.integration import make_wrapper
 from task4_indexer_streaming_v2.api import score_topk,library,verify_sources
 verify_sources();lib=library()
 lib.task4_streaming_v2_debug.argtypes=[ctypes.c_void_p]*11+[ctypes.c_uint32]*4+[ctypes.c_uint64];lib.task4_streaming_v2_debug.restype=ctypes.c_int
 reference=make_wrapper(fp8_fp4_mqa_logits,variant=2,min_rows=0)
 torch.manual_seed(731);recs=[]
 result=dict(status='running',GPU_used=True,gpu=a.gpu,cases=recs,passed=False,performance_scope='operator only',limitations=['ambiguous/NaN rows execute actual original scorer+selector; original atomic ordering remains nondeterministic','nonambiguous selected set exact, unordered output position not guaranteed','host flags synchronization included; not CUDA Graph capturable'])
 def save():(a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
 save()
 def timing(f,g):
  samples=[]
  for rep in range(6):
   row={}
   for label,fn in ([('reference',f),('candidate',g)]if rep%2==0 else [('candidate',g),('reference',f)]):
    for _ in range(2):fn()
    s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);s.record()
    for _ in range(4):fn()
    e.record();e.synchronize();row[label]=s.elapsed_time(e)/4
   samples.append(row)
  med={k:statistics.median(x[k]for x in samples)for k in ('reference','candidate')}
  return dict(samples=samples,median_ms=med,speedup=med['reference']/med['candidate'])
 try:
  cases=CASES[:2]if a.quick else CASES
  for m,n in cases:
   q=torch.randn(m,64,128,device='cuda').mul_(.3).to(torch.float8_e4m3fn)
   kv=torch.randn(n,128,device='cuda').mul_(.3).to(torch.float8_e4m3fn)
   weights=torch.randn(m,64,device='cuda').mul_(.1)
   scales=torch.pow(2.,torch.randint(-5,3,(n,),device='cuda').float())
   starts=torch.tensor([0 if i%2==0 else n//3 for i in range(m)],device='cuda',dtype=torch.int32)
   ends=torch.tensor([n if i%3 else max(int(starts[i]),n-257)for i in range(m)],device='cuda',dtype=torch.int32)
   if m>4:ends[0]=starts[0];ends[1]=starts[1]+17;ends[2]=starts[2]+511;ends[3]=starts[3]+512
   width=n;lengths=ends-starts;zero=torch.zeros_like(starts)
   for kind in ('normal','zero_kv','nan_q'):
    if kind=='zero_kv':kv.zero_()
    if kind=='nan_q':q.view(torch.uint8)[0,0,0]=127
    logits=reference((q,None),(kv,scales),weights,starts,ends,width,logits_dtype=torch.float32)
    refidx=torch.empty((m,512),device='cuda',dtype=torch.int32)
    ops.top_k_per_row_prefill(logits,zero,lengths,refidx,m,logits.stride(0),1,512)
    for chunk in (2048,4096):
     splits=(width+3+chunk-1)//chunk;cw=splits*512
     vals=torch.empty((m,cw),device='cuda');ids=torch.empty((m,cw),device='cuda',dtype=torch.int32)
     discarded=torch.empty((m,splits),device='cuda');exceptions=torch.empty((m,splits),device='cuda',dtype=torch.int32)
     guard=torch.full((m*splits*chunk+2048,),-777.,device='cuda');debug=guard[1024:-1024].view(m,splits*chunk)
     e=lib.task4_streaming_v2_debug(*[x.data_ptr()for x in [q,kv,scales,weights,starts,ends,vals,ids,debug,discarded,exceptions]],m,n,splits,chunk,torch.cuda.current_stream().cuda_stream)
     if e:raise RuntimeError(lib.task4_streaming_v2_error().decode())
     out,_,_,diag=score_topk(q,kv,scales,weights,starts,ends,width,reference=reference,chunk=chunk,return_candidates=True)
     torch.cuda.synchronize()
     score_equal=True;selected_valid=True;sets_equal=True
     for row in range(m):
      length=int(lengths[row]);shift=int(starts[row])%4
      r=logits[row,:length];c=debug[row,shift:shift+length]
      if not torch.equal(r.view(torch.uint8),c.view(torch.uint8)):score_equal=False
      ri=refidx[row];ci=out[row];valid=ci[ci>=0]
      if len(valid)!=min(512,length)or (len(valid)and (int(valid.min())<0 or int(valid.max())>=length or valid.unique().numel()!=valid.numel())):selected_valid=False
      if length>512:
       threshold=r.topk(512).values[-1]
       if not bool((r[valid]>=threshold).all()):selected_valid=False
       required=(r>threshold).nonzero().flatten()
       if not bool(torch.isin(required,valid).all()):selected_valid=False
      if not torch.equal(ri.sort().values,ci.sort().values):sets_equal=False
      if row not in diag["fallback_rows"] and not torch.equal(ri.sort().values,ci.sort().values):selected_valid=False
     if kind=='zero_kv':selected_valid &= all(i in diag['fallback_rows'] for i in range(m)if int(lengths[i])>512)
     if kind=='nan_q':selected_valid &= 0 in diag['fallback_rows']
     guards=bool((guard[:1024]==-777).all()and(guard[-1024:]==-777).all())
     rec=dict(rows=m,keys=n,chunk=chunk,kind=kind,score_byte_exact=score_equal,top512_semantically_exact=selected_valid,selected_sets_equal_to_actual_backend=sets_equal,guards=guards,protocol=diag)
     rec['passed']=score_equal and selected_valid and guards;recs.append(rec);save();print(json.dumps(rec),flush=True)
     if not rec['passed']:raise RuntimeError('numeric gate failed')
     if kind=='normal':
      def refcall():
       ll=reference((q,None),(kv,scales),weights,starts,ends,width,logits_dtype=torch.float32)
       ops.top_k_per_row_prefill(ll,zero,lengths,refidx,m,ll.stride(0),1,512)
      rec['timing']=timing(refcall,lambda:score_topk(q,kv,scales,weights,starts,ends,width,reference=reference,chunk=chunk))
      rec['scratch_dense_bytes']=((m+1)//2*2)*((width+255)//256*256)*4
      rec['scratch_candidate_values_ids_bytes']=m*cw*8
      save();print(json.dumps(dict(rows=m,chunk=chunk,timing=rec['timing']['median_ms'],speedup=rec['timing']['speedup'])),flush=True)
  result['passed']=True;result['status']='GPU_operator_gate_passed'
 except Exception as e:result['status']='failed';result['error']=str(e);raise
 finally:save()
if __name__=='__main__':main()
