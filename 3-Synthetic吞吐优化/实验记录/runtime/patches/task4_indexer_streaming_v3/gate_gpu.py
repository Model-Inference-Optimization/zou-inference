"""Root-only GPU gate: exact score, semantic top512, graph mutation, full API."""
from pathlib import Path
import argparse,ctypes,json,os,statistics,subprocess,sys,time
ROOT=Path(__file__).resolve().parent;TASK4=ROOT.parents[2]
CASES=[(5,2049),(17,8195),(129,32771),(4288,8577),(508,131071)]

def main():
 p=argparse.ArgumentParser();p.add_argument("--execute",action="store_true");p.add_argument("--gpu",type=int,choices=range(4,8),default=4);p.add_argument("--output",type=Path);p.add_argument("--quick",action="store_true");p.add_argument("--repeats",type=int,default=4);p.add_argument("--iters",type=int,default=2);a=p.parse_args()
 if not a.execute:print(json.dumps(dict(status="not_executed",cases=CASES,GPU=False)));return
 if os.environ.get("CUDA_VISIBLE_DEVICES")!=str(a.gpu):raise RuntimeError("matching single allowed GPU required")
 if not a.output or a.output.exists()or not a.output.resolve().is_relative_to(TASK4/"results"):raise RuntimeError("fresh task4/results output required")
 busy=subprocess.check_output(["nvidia-smi","-i","4,5,6,7","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
 if busy:raise RuntimeError("GPU allocation occupied; no service signalled")
 a.output.mkdir(parents=True);sys.path.insert(0,str(ROOT.parent));os.environ["TASK4_RUNTIME"]="0"
 for env,name in[("XDG_CACHE_HOME","xdg"),("TMPDIR","tmp"),("TORCH_EXTENSIONS_DIR","torch"),("TRITON_CACHE_DIR","triton"),("CUDA_CACHE_PATH","cuda")]:
  d=TASK4/"runtime/cache/indexer-streaming-v3-gate"/name;d.mkdir(parents=True,exist_ok=True);os.environ[env]=str(d)
 import torch
 from vllm import _custom_ops as ops
 from vllm.utils.deep_gemm import fp8_fp4_mqa_logits
 from task4_indexer_ragged.integration import make_wrapper
 from task4_indexer_streaming_v3.api import Workspace,score_topk,library,verify_sources
 verify_sources();lib=library()
 lib.task4_streaming_v3_debug.argtypes=[ctypes.c_void_p]*10+[ctypes.c_uint32]*5+[ctypes.c_uint64];lib.task4_streaming_v3_debug.restype=ctypes.c_int
 reference=make_wrapper(fp8_fp4_mqa_logits,variant=2,min_rows=0)
 torch.manual_seed(731);recs=[]
 result=dict(status="running",GPU_used=True,gpu=a.gpu,cases=recs,passed=False,performance_scope="complete isolated score+top512 API; no official benchmark claim",limitations=["unordered tied-cutoff subset may differ from original atomic arrival order","nonfinite computed score or invalid bounds set status; caller must reject nonzero status","workspace is per-stream and nonreentrant; output overwritten next call"])
 def save():(a.output/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
 save()
 def timing(f,g):
  samples=[]
  for rep in range(a.repeats):
   row={}
   for label,fn in([("reference",f),("candidate",g)]if rep%2==0 else[("candidate",g),("reference",f)]):
    fn();torch.cuda.synchronize();t=time.perf_counter();s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);s.record()
    for _ in range(a.iters):fn()
    e.record();e.synchronize();row[label]=s.elapsed_time(e)/a.iters;row[label+"_wall_ms"]=(time.perf_counter()-t)*1000/a.iters
   samples.append(row)
  med={k:statistics.median(x[k]for x in samples)for k in samples[0]}
  return dict(samples=samples,median_ms=med,speedup=med["reference"]/med["candidate"],wall_speedup=med["reference_wall_ms"]/med["candidate_wall_ms"])
 def guarded_ws(m,n,chunk):
  ws=Workspace(m,n,device="cuda:0",chunk=chunk);guards=[]
  for name,t in[("values",ws.values),("ids",ws.ids),("output",ws.output),("status",ws.status)]:
   sentinel=-777. if t.dtype==torch.float32 else -777777
   buf=torch.full((t.numel()+512,),sentinel,device="cuda",dtype=t.dtype);setattr(ws,name,buf[256:-256].view(t.shape));guards.append((buf,sentinel))
  return ws,guards
 def guards_ok(guards):return all(bool((g[:256]==s).all()and(g[-256:]==s).all())for g,s in guards)
 def check_membership(logits,lengths,out):
  # Vectorized gate avoids thousands of tiny D2H syncs at realM4288.
  length=lengths.to(torch.int64);valid=out>=0;count=valid.sum(1)
  if not bool((count==torch.clamp(length,max=512)).all()):return False
  if not bool(((~valid)|(out<length[:,None])).all()):return False
  sorted_ids=out.sort(1).values;dupes=(sorted_ids[:,1:]==sorted_ids[:,:-1])&(sorted_ids[:,1:]>=0)
  if bool(dupes.any()):return False
  short=length<=512;expected=torch.arange(512,device=out.device,dtype=out.dtype)[None,:].expand_as(out)
  want=torch.where(expected<length[:,None],expected,-1)
  if not bool((out[short]==want[short]).all()):return False
  long=~short
  if not bool(long.any()):return True
  # Bounded row chunks retain the same workspace cap for correctness scratch.
  for begin in range(0,logits.shape[0],64):
   ll=logits[begin:begin+64];nn=length[begin:begin+64];oo=out[begin:begin+64].long();islong=nn>512
   if not bool(islong.any()):continue
   mask=torch.arange(ll.shape[1],device=ll.device)[None,:]<nn[:,None]
   vv=torch.where(mask,ll,-float("inf"));threshold=vv.topk(512,dim=1).values[:,-1]
   selected=ll.gather(1,oo.clamp(min=0));ge=(selected>=threshold[:,None]).all(1)
   got_gt=(selected>threshold[:,None]).sum(1);need_gt=(vv>threshold[:,None]).sum(1)
   if not bool((ge[islong]&(got_gt[islong]==need_gt[islong])).all()):return False
  return True
 try:
  for m,n in(CASES[:2]if a.quick else CASES):
   q=torch.randn(m,64,128,device="cuda").mul_(.3).to(torch.float8_e4m3fn)
   kv=torch.randn(n,128,device="cuda").mul_(.3).to(torch.float8_e4m3fn)
   weights=torch.randn(m,64,device="cuda").mul_(.1);scales=torch.pow(2.,torch.randint(-5,3,(n,),device="cuda").float())
   host_starts=[0 if i%2==0 else n//3 for i in range(m)]
   host_ends=[n if i%3 else max(host_starts[i],n-257)for i in range(m)]
   host_ends[0]=host_starts[0];host_ends[1]=host_starts[1]+17;host_ends[2]=host_starts[2]+511;host_ends[3]=host_starts[3]+512
   starts=torch.tensor(host_starts,device="cuda",dtype=torch.int32);ends=torch.tensor(host_ends,device="cuda",dtype=torch.int32);lengths=ends-starts;zero=torch.zeros_like(starts)
   q0=q.clone();kv0=kv.clone();w0=weights.clone()
   for chunk in(2048,4096):
    q.copy_(q0);kv.copy_(kv0);weights.copy_(w0)
    ws,guards=guarded_ws(m,n,chunk)
    for kind in(["normal","zero_kv"]if m<130 else["normal"]):
     if kind=="zero_kv":kv.zero_()
     logits=reference((q,None),(kv,scales),weights,starts,ends,n,logits_dtype=torch.float32)
     refidx=torch.empty((m,512),device="cuda",dtype=torch.int32);ops.top_k_per_row_prefill(logits,zero,lengths,refidx,m,logits.stride(0),1,512)
     # Debug score materialization is gate-only, absent from production candidate.
     dbg_guard=torch.full((m*ws.splits*chunk+512,),-777.,device="cuda");debug=dbg_guard[256:-256].view(m,ws.splits*chunk)
     ws.status.zero_();e=lib.task4_streaming_v3_debug(*[x.data_ptr()for x in[q,kv,scales,weights,starts,ends,ws.values,ws.ids,ws.status,debug]],m,n,ws.splits,chunk,n,torch.cuda.current_stream().cuda_stream)
     if e:raise RuntimeError(lib.task4_streaming_v3_error().decode())
     score_equal=True
     for begin in range(0,m,64):
      end=min(m,begin+64);row_starts=starts[begin:end];row_lengths=lengths[begin:end]
      offsets=torch.arange(n,device="cuda")[None,:]+(row_starts%4)[:,None]
      candidate_scores=debug[begin:end].gather(1,offsets.long())
      mask=torch.arange(n,device="cuda")[None,:]<row_lengths[:,None]
      rr=torch.where(mask,logits[begin:end,:n],0.).contiguous()
      cc=torch.where(mask,candidate_scores,0.).contiguous()
      if not torch.equal(rr.view(torch.uint8),cc.view(torch.uint8)):score_equal=False;break
     out=ws.run(q,kv,scales,weights,starts,ends,n);torch.cuda.synchronize()
     semantic=check_membership(logits,lengths,out);status_zero=not bool(ws.status.any());guard_ok=guards_ok(guards)and bool((dbg_guard[:256]==-777).all()and(dbg_guard[-256:]==-777).all())
     rec=dict(rows=m,keys=n,chunk=chunk,kind=kind,score_byte_exact=score_equal,top512_semantically_exact=semantic,status_zero=status_zero,guards=guard_ok,selected_sets_equal_to_original=bool(torch.equal(out.sort().values,refidx.sort().values)),ordered_output_equal_to_original=bool(torch.equal(out,refidx)),scratch_bytes=ws.scratch_bytes,within_cap256=ws.scratch_bytes<=256*1024**2)
     rec["passed"]=score_equal and semantic and status_zero and guard_ok;recs.append(rec);save();print(json.dumps(rec),flush=True)
     if not rec["passed"]:raise RuntimeError("score/membership/guards failure")
     if kind=="normal":
      def refcall():
       ll=reference((q,None),(kv,scales),weights,starts,ends,n,logits_dtype=torch.float32);ops.top_k_per_row_prefill(ll,zero,lengths,refidx,m,ll.stride(0),1,512)
      candidate=lambda:ws.run(q,kv,scales,weights,starts,ends,n)
      rec["complete_api_reused_workspace_timing"]=timing(refcall,candidate)
      rec["complete_api_allocating_timing"]=timing(refcall,lambda:score_topk(q,kv,scales,weights,starts,ends,n,chunk=chunk))
      graph=torch.cuda.CUDAGraph();candidate();torch.cuda.synchronize()
      with torch.cuda.graph(graph):graph_out=candidate()
      mutations=[];initial_starts=starts.clone();initial_ends=ends.clone()
      for mutation in range(2):
       q.view(torch.uint8)[-1].copy_(q.view(torch.uint8)[-2]);weights.mul_(.91);kv.view(torch.uint8)[0].copy_(kv.view(torch.uint8)[1]);starts[4].add_(1);ends[4].sub_(7);lengths=ends-starts;graph.replay();torch.cuda.synchronize()
       fresh=reference((q,None),(kv,scales),weights,starts,ends,n,logits_dtype=torch.float32)
       ok=check_membership(fresh,lengths,graph_out)and not bool(ws.status.any())and guards_ok(guards);mutations.append(ok)
      rec["graph_replay_mutable_inputs"]=mutations
      if not all(mutations):raise RuntimeError("graph replay failure")
      starts.copy_(initial_starts);ends.copy_(initial_ends);lengths=ends-starts
      refgraph=torch.cuda.CUDAGraph();refcall();torch.cuda.synchronize()
      with torch.cuda.graph(refgraph):refcall()
      rec["complete_graph_timing"]=timing(refgraph.replay,graph.replay)
      save()
     del dbg_guard,debug,logits,refidx
    # Invalid device bounds and nonfinite computed scores are explicitly signalled.
    saved_end=ends.clone();ends[-1]=n+1;ws.run(q,kv,scales,weights,starts,ends,n);torch.cuda.synchronize();invalid_flag=bool(ws.status[-1]&2);ends.copy_(saved_end)
    saved_scale=scales.clone();weights.abs_();scales.fill_(float("inf"));ws.run(q,kv,scales,weights,starts,ends,n);torch.cuda.synchronize();nonfinite_flag=bool(ws.status[4:].any())if m>4 else bool(ws.status.any());scales.copy_(saved_scale)
    ws.run(q,kv,scales,weights,starts,ends,n-17);torch.cuda.synchronize();underwidth_flag=bool((ws.status&2).any())
    rec["underwidth_flagged"]=underwidth_flag
    rec["invalid_bounds_flagged"]=invalid_flag;rec["nonfinite_score_flagged"]=nonfinite_flag
    if not invalid_flag or not nonfinite_flag or not underwidth_flag:raise RuntimeError("status signalling failed")
    save()
  result["passed"]=True;result["status"]="GPU_operator_gate_passed"
 except Exception as e:result["status"]="failed";result["error"]=str(e);raise
 finally:save()
if __name__=="__main__":main()
