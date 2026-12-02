from pathlib import Path
import os,json,time,statistics,hashlib,datetime,sys
R=Path(__file__).resolve().parents[3]
OUT=R/"results/ag-pad-gate-001"
COUNTS=[(80,75,70,75),(160,155,150,145),(2120,2080,2090,2040),(4175,4175,4175,4170),(8270,8270,8270,8260)]
def main():
 assert os.environ.get("CUDA_VISIBLE_DEVICES")=="0,1,2,3" and os.environ.get("WORLD_SIZE")=="4"
 assert not os.environ.get("PYTHONPATH") and not os.environ.get("TASK4_RUNTIME")
 import torch
 import torch.distributed as dist
 import triton
 from datetime import timedelta
 sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
 from c64_ag_pad.kernels import compact_kernel
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 rank=int(os.environ["RANK"]);torch.cuda.set_device(rank);dev=torch.device("cuda",rank)
 dist.init_process_group("gloo",timeout=timedelta(seconds=180))
 from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
 comms=[PyNcclCommunicator(dist.group.WORLD,device=dev) for _ in range(2)];assert not any(c.disabled for c in comms)
 streams=[torch.cuda.Stream() for _ in range(2)]
 def emit(x):
  with (OUT/("rank"+str(rank)+".jsonl")).open("a") as f:f.write(json.dumps(x)+"\n")
 records=[]
 for counts in COUNTS:
  n=counts[rank];total=sum(counts);w=max(counts)
  for h in [4288,4304]:
   inp=torch.empty((n,h),device=dev,dtype=torch.uint8)
   refs=[torch.empty((total,h),device=dev,dtype=torch.uint8) for _ in range(2)]
   padded=[torch.zeros((w,h),device=dev,dtype=torch.uint8) for _ in range(2)]
   gathered=[torch.empty((4*w,h),device=dev,dtype=torch.uint8) for _ in range(2)]
   guards=[torch.full((total*h+32,),177,device=dev,dtype=torch.uint8) for _ in range(2)]
   outs=[x[16:-16].view(total,h) for x in guards]
   def original(lane):comms[lane].all_gatherv(refs[lane],inp,list(counts))
   def candidate(lane):
    padded[lane][:n].copy_(inp)
    comms[lane].all_gather(gathered[lane],padded[lane])
    compact_kernel[(triton.cdiv(total*h,1024),)](gathered[lane],outs[lane],w,h,*counts,B=1024)
   inp.zero_();torch.cuda.synchronize()
   for lane in range(2):
    with torch.cuda.stream(streams[lane]):original(lane);candidate(lane)
    streams[lane].synchronize()
   og=[];cg=[]
   for lane in range(2):
    a,b=torch.cuda.CUDAGraph(),torch.cuda.CUDAGraph()
    with torch.cuda.graph(a,stream=streams[lane]):original(lane)
    with torch.cuda.graph(b,stream=streams[lane]):candidate(lane)
    og.append(a);cg.append(b)
   checks=[]
   for gen in range(3):
    # Source-rank-labelled independent CPU bytes; includes zeros and full range.
    cpu=((torch.arange(n*h,dtype=torch.int64).view(n,h)*17+rank*31+gen*73)%256).to(torch.uint8)
    inp.copy_(cpu);before=inp.clone();torch.cuda.synchronize()
    expected=torch.cat([((torch.arange(c*h,dtype=torch.int64).view(c,h)*17+who*31+gen*73)%256).to(torch.uint8) for who,c in enumerate(counts)]).to(dev)
    for lane in range(2):
     for mode in ["eager","graph"]:
      outs[lane].fill_(88);torch.cuda.synchronize()
      with torch.cuda.stream(streams[lane]):
       if mode=="eager":original(lane);candidate(lane)
       else:og[lane].replay();cg[lane].replay()
      streams[lane].synchronize()
      passed=bool(torch.equal(inp,before) and torch.equal(outs[lane],expected) and torch.equal(refs[lane],expected) and torch.all(guards[lane][:16]==177) and torch.all(guards[lane][-16:]==177))
      checks.append({"generation":gen,"lane":lane,"mode":mode,"byte_exact":passed})
   flags=[None]*4;dist.all_gather_object(flags,all(x["byte_exact"] for x in checks));assert all(flags),"allrankbytegatefailed"
   def timed(fn):
    torch.cuda.synchronize();dist.barrier()
    with torch.cuda.stream(streams[0]):
     for _ in range(3):fn()
     a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record()
     for _ in range(20):fn()
     b.record()
    b.synchronize();us=a.elapsed_time(b)*1000/20
    vals=[None]*4;dist.all_gather_object(vals,us);return max(vals)
   times={}
   for mode in ["eager","graph"]:
    funcs=[lambda:original(0),lambda:candidate(0)] if mode=="eager" else [og[0].replay,cg[0].replay]
    data={0:[],1:[]}
    for arm in [0,1,1,0,0,1,1,0]:data[arm].append(timed(funcs[arm]))
    times[mode]={"baseline_us":data[0],"candidate_us":data[1],"speedup":statistics.median(data[0])/statistics.median(data[1])}
   row={"rank":rank,"counts":counts,"row_bytes":h,"checks":checks,"timings":times,"passed":True};emit(row);records.append(row);print(json.dumps({k:v for k,v in row.items() if k!="checks"}),flush=True)
   del cg,og,inp,refs,padded,gathered,outs,guards;torch.cuda.synchronize();dist.barrier()
 gathered_records=[None]*4;dist.all_gather_object(gathered_records,records)
 if rank==0:
  with (OUT/"summary.json").open("x") as f:json.dump({"passed":True,"physical_GPUs":[0,1,2,3],"standalone_only":True,"full_model_qualified":False,"byte_exact_all":True,"records_by_rank":gathered_records},f,indent=2)
 dist.barrier();dist.destroy_process_group()
if __name__=="__main__":main()
