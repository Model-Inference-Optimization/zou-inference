from pathlib import Path
import os,json,statistics
from datetime import timedelta
R=Path(__file__).resolve().parents[3];O=R/'results/b12x-bf16-rs-gate-001'
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3' and os.environ.get('WORLD_SIZE')=='4'
import torch,torch.distributed as dist
torch.set_num_threads(2);torch.set_num_interop_threads(1);rank=int(os.environ['RANK']);torch.cuda.set_device(rank);dev=torch.device('cuda',rank)
dist.init_process_group('gloo',timeout=timedelta(seconds=180))
from b12x.comm.pcie import PCIeTwoShotBF16,query_from_runtime,plan
from b12x.preparation.types import require_prepared
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
comms=[PyNcclCommunicator(dist.group.WORLD,device=dev) for _ in range(2)];streams=[torch.cuda.Stream() for _ in range(2)];records=[]
for kind in ['RS','AG']:
 h=4096 if kind=='RS' else 2152
 runtimes=[PCIeTwoShotBF16.from_exchange_group(exchange_group=dist.group.WORLD,device=dev,max_rows=640,row_elems=h) for _ in range(2)]
 for count in [40,80,160]:
  for lane in range(2):
   runtime=runtimes[lane];comm=comms[lane];stream=streams[lane];n_in=count*4 if kind=='RS' else count;n_out=count if kind=='RS' else count*4
   x=torch.zeros((n_in,h),device=dev,dtype=torch.bfloat16);out=torch.empty((n_out,h),device=dev,dtype=torch.bfloat16);ref=torch.empty_like(out)
   surface='PCIeTwoShotBF16.'+('reduce_scatter' if kind=='RS' else 'all_gather')
   query=query_from_runtime(runtime,surface=surface,call={'payload':x,'out':out,'threads':256,'block_limit':32});pl=plan(query,runtime=runtime);require_prepared(pl,'comm.pcie',dev);dist.barrier()
   def candidate():
    fn=runtime.reduce_scatter if kind=='RS' else runtime.all_gather
    return fn(x,out,plan=pl,threads=256,block_limit=32)
   def native():
    if kind=='RS':comm.reduce_scatter(ref,x,stream=stream)
    else:comm.all_gather(ref,x,stream=stream)
   torch.cuda.synchronize()
   with torch.cuda.stream(stream):
    for _ in range(3):candidate();native()
   stream.synchronize();cg=torch.cuda.CUDAGraph();bg=torch.cuda.CUDAGraph()
   with runtime.capture(plan=pl):
    with torch.cuda.graph(cg,stream=stream):candidate()
   with torch.cuda.graph(bg,stream=stream):native()
   checks=[]
   for generation in range(3):
    def vals(who,rows):
     a=torch.arange(rows*h,dtype=torch.int64).reshape(rows,h)
     if kind=='AG':return ((a*13+who*31+generation*17+lane*7)%65536).to(torch.int16).view(torch.bfloat16)
     if generation==0:return (((a*13+who*7+lane*17)%63-31).float()/32).to(torch.bfloat16)
     if generation==1:return (torch.sin(a.float()*.013+who*1.7+lane)*3.1).to(torch.bfloat16)
     return ((((a*11+who*17+lane*19)%127-63).float()/63)*torch.where((a+who)%13==0,100.,.01)).to(torch.bfloat16)
    x.copy_(vals(rank,n_in));before=x.view(torch.int16).clone();oracle=(torch.cat([vals(w,count) for w in range(4)]) if kind=='AG' else sum(vals(w,n_in)[rank*count:(rank+1)*count].double() for w in range(4)).to(torch.bfloat16)).to(dev);torch.cuda.synchronize();dist.barrier()
    for mode in ['eager','graph']:
     with torch.cuda.stream(stream):
      if mode=='eager':candidate();native()
      else:cg.replay();bg.replay()
     stream.synchronize();exact=torch.equal(out.view(torch.int16),oracle.view(torch.int16));immutable=torch.equal(x.view(torch.int16),before)
     if kind=='AG':rel=0 if exact else 1;cos=1 if exact else 0;finite=True
     else:
      a=out.float().flatten();b=oracle.float().flatten();rel=float((a-b).norm()/b.norm().clamp_min(1e-20));cos=float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-20));finite=bool(torch.isfinite(a).all())
     checks.append({'generation':generation,'mode':mode,'exact':exact,'relL2':rel,'cosine':cos,'input_immutable':immutable,'passed':immutable and finite and (exact if kind=='AG' else rel<=.03 and cos>=.999)})
   flags=[None]*4;dist.all_gather_object(flags,all(x['passed'] for x in checks));assert all(flags),'B12Xnumericfailed'
   def timed(fn):
    torch.cuda.synchronize();dist.barrier()
    with torch.cuda.stream(stream):
     for _ in range(5):fn()
     a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record()
     for _ in range(20):fn()
     b.record()
    b.synchronize();v=a.elapsed_time(b)*1000/20;vs=[None]*4;dist.all_gather_object(vs,v);return max(vs)
   times={'native_us':[],'candidate_us':[]}
   for arm in [0,1,1,0]:times['native_us' if arm==0 else 'candidate_us'].append(timed(bg.replay if arm==0 else cg.replay))
   row={'rank':rank,'kind':kind,'count':count,'lane':lane,'checks':checks,'times':times,'speedup':statistics.median(times['native_us'])/statistics.median(times['candidate_us']),'passed':True};records.append(row)
   with (O/f'rank{rank}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   if rank==0:print(json.dumps({k:row[k] for k in ['kind','count','lane','times','speedup','passed']}),flush=True)
   del cg,bg,x,out,ref,oracle,before;torch.cuda.synchronize();dist.barrier()
 for runtime in runtimes:runtime.close()
allrows=[None]*4;dist.all_gather_object(allrows,records)
if rank==0:(O/'summary.json').write_text(json.dumps({'passed':True,'physical_GPUs':[0,1,2,3],'records_by_rank':allrows,'model_quality_established':False},indent=2))
dist.destroy_process_group()
