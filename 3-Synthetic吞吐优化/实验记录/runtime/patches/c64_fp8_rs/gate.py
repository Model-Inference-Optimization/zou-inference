from pathlib import Path
import os,json,statistics,hashlib,argparse,datetime
R=Path(__file__).resolve().parents[3]
SHAPES=[(40,40,40,40),(80,80,80,80),(160,160,160,160),(80,75,70,75),(2090,40,40,40),(4175,75,75,75),(4175,4175,75,75),(8270,75,75,75)]
def main():
 p=argparse.ArgumentParser();p.add_argument('run_id');a=p.parse_args();O=R/'results'/a.run_id
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3' and os.environ.get('WORLD_SIZE')=='4'
 assert not os.environ.get('TASK4_RUNTIME') and not os.environ.get('PYTHONPATH')
 import torch,torch.distributed as dist
 from datetime import timedelta
 from kernels import reduce_scatterv,WIDTH
 torch.set_num_threads(2);torch.set_num_interop_threads(1);rank=int(os.environ['RANK']);torch.cuda.set_device(rank);dev=torch.device('cuda',rank)
 dist.init_process_group('gloo',timeout=timedelta(seconds=180))
 from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
 comms=[PyNcclCommunicator(dist.group.WORLD,device=dev) for _ in range(2)];assert not any(c.disabled for c in comms)
 streams=[torch.cuda.Stream() for _ in range(2)];records=[]
 def save(row):
  with (O/f'rank{rank}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 def metric(x,y):
  if x.numel()==0:return {'relL2':0.,'cosine':1.,'exact':True,'finite':True,'passed':True}
  a=x.float().flatten();b=y.float().flatten();rel=float((a-b).norm()/b.norm().clamp_min(1e-20));cos=float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-20)) if bool(torch.count_nonzero(b)) else float(torch.equal(x,y))
  return {'relL2':rel,'cosine':cos,'exact':bool(torch.equal(x,y)),'finite':bool(torch.isfinite(a).all()),'passed':bool(torch.isfinite(a).all()) and rel<=.03 and cos>=.999}
 for counts in SHAPES:
  n=counts[rank];total=sum(counts);off=sum(counts[:rank]);uniform=len(set(counts))==1
  for kind,h,dtype in [('RS',4096,torch.bfloat16)]:
   inputs=[torch.zeros((n if kind=='AG' else total,h),device=dev,dtype=dtype) for _ in range(2)]
   raw=[torch.full(((total if kind=='AG' else n)*h+32,),3,device=dev,dtype=dtype) for _ in range(2)]
   outs=[x[16:-16].view(total if kind=='AG' else n,h) for x in raw]
   refs=[torch.empty_like(o) for o in outs];scratch=[torch.empty((4*n,WIDTH),device=dev,dtype=torch.uint8) for _ in range(2)];packed=[torch.empty((total,WIDTH),device=dev,dtype=torch.uint8) for _ in range(2)]
   def cand(l):
    if kind=='AG':allgatherv(comms[l],inputs[l],outs[l],counts,streams[l])
    else:reduce_scatterv(comms[l],inputs[l],outs[l],scratch[l],counts,streams[l],packed[l])
   def native(l):
    c=comms[l]
    if kind=='AG':c.all_gather(refs[l],inputs[l],streams[l]) if uniform else c.all_gatherv(refs[l],inputs[l],list(counts),streams[l])
    else:c.reduce_scatter(refs[l],inputs[l],stream=streams[l]) if uniform else c.reduce_scatterv(refs[l],inputs[l],list(counts),stream=streams[l])
   torch.cuda.synchronize()
   for l in range(2):
    with torch.cuda.stream(streams[l]):native(l);cand(l)
    streams[l].synchronize()
   graphs=[];native_graphs=[]
   for l in range(2):
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=streams[l]):cand(l)
    graphs.append(g);g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=streams[l]):native(l)
    native_graphs.append(g)
   checks=[];oracles={}
   for generation in range(3):
    for l in range(2):
     def values(who,rows):
      x=torch.arange(rows*h,dtype=torch.int64).view(rows,h)
      if kind=='AG':return ((x*13+who*31+generation*17+l*7)%256).to(dtype)
      if generation==0:return (((x*13+who*7+l*17)%63-31).float()/32).to(dtype)
      if generation==1:return (torch.sin(x.float()*.013+who*1.7+l)*3.1).to(dtype)
      return ((((x*11+who*17+l*19)%127-63).float()/63)*torch.where((x+who)%13==0,100.,.01)).to(dtype)
     inputs[l].copy_(values(rank,inputs[l].shape[0]));before=inputs[l].clone();torch.cuda.synchronize()
     oracle=(torch.cat([values(who,c) for who,c in enumerate(counts)]) if kind=='AG' else sum(values(who,total)[off:off+n].double() for who in range(4)).to(dtype)).to(dev)
     oracles[l]=oracle
     for mode in ['eager','graph']:
      with torch.cuda.stream(streams[l]):
       native(l) if mode=='eager' else native_graphs[l].replay()
       cand(l) if mode=='eager' else graphs[l].replay()
      streams[l].synchronize()
      cmp=metric(outs[l],oracle);baseline=metric(refs[l],oracle);cross=metric(outs[l],refs[l]);immutable=bool(torch.equal(inputs[l],before));guards=bool(torch.all(raw[l][:16]==3)&torch.all(raw[l][-16:]==3))
      ok=immutable and guards and cmp['passed'] and baseline['passed'] and cross['passed']
      if kind=='AG':ok &= cmp['exact'] and baseline['exact']
      checks.append({'generation':generation,'lane':l,'mode':mode,'candidate_oracle':cmp,'native_oracle':baseline,'cross':cross,'immutable':immutable,'guards':guards,'passed':ok})
   # Concurrent lanes use independent communicator, input/output/scratch/graphs.
   torch.cuda.synchronize()
   for l in [0,1]:
    with torch.cuda.stream(streams[l]):graphs[l].replay()
   torch.cuda.synchronize()
   for l in [0,1]:
    cmp=metric(outs[l],oracles[l]);checks.append({'concurrent_lane':l,'comparison':cmp,'passed':cmp['passed'] and (cmp['exact'] if kind=='AG' else True)})
   flags=[None]*4;dist.all_gather_object(flags,all(x['passed'] for x in checks));save({'counts':counts,'kind':kind,'checks':checks,'all_rank_pass':all(flags)});assert all(flags),'numerical screen failed'
   def timed(fn):
    torch.cuda.synchronize();dist.barrier()
    with torch.cuda.stream(streams[0]):
     for _ in range(5):fn()
     start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);start.record()
     for _ in range(20):fn()
     end.record()
    end.synchronize();v=start.elapsed_time(end)*1000/20;allv=[None]*4;dist.all_gather_object(allv,v);return max(allv)
   times={}
   for mode in ['eager','graph']:
    arms=[lambda:native(0),lambda:cand(0)] if mode=='eager' else [native_graphs[0].replay,graphs[0].replay]
    vals=[[],[]]
    for arm in [0,1,1,0]:vals[arm].append(timed(arms[arm]))
    times[mode]={'native_us':vals[0],'candidate_us':vals[1],'speedup':statistics.median(vals[0])/statistics.median(vals[1])}
   row={'rank':rank,'counts':counts,'kind':kind,'timings':times};save(row);records.append(row)
   if rank==0:print(json.dumps(row),flush=True)
   del graphs,native_graphs,inputs,outs,raw,refs,scratch,packed,oracle;torch.cuda.synchronize();dist.barrier()
 gathered=[None]*4;dist.all_gather_object(gathered,records)
 if rank==0:
  with (O/'summary.json').open('x') as f:json.dump({'passed':True,'full_model_qualified':False,'physical_gpus':[0,1,2,3],'records_by_rank':gathered},f,indent=2)
 dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
