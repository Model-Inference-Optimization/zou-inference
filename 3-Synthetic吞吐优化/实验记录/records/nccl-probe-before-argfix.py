from pathlib import Path
import os,json,time,statistics,hashlib,datetime,argparse
R=Path(__file__).resolve().parents[3]
SHAPES=[(40,40,40,40),(80,80,80,80),(160,160,160,160),(80,75,70,75),(160,155,150,145),(2120,2080,2090,2040),(4175,4175,4175,4170)]
def main():
 parser=argparse.ArgumentParser();parser.add_argument("--run",required=True);args=parser.parse_args()
 out=R/"results"/args.run
 assert os.environ.get("CUDA_VISIBLE_DEVICES")=="0,1,2,3" and os.environ.get("WORLD_SIZE")=="4"
 assert not os.environ.get("PYTHONPATH") and not os.environ.get("TASK4_RUNTIME")
 import torch
 import torch.distributed as dist
 from datetime import timedelta
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 rank=int(os.environ["RANK"]);torch.cuda.set_device(rank);dev=torch.device("cuda",rank)
 dist.init_process_group("gloo",timeout=timedelta(seconds=180))
 from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
 comm=PyNcclCommunicator(dist.group.WORLD,device=dev);assert not comm.disabled
 stream=torch.cuda.Stream();records=[]
 for counts in SHAPES:
  n=counts[rank];total=sum(counts);uniform=len(set(counts))==1
  for kind,h,dtype in [("packet_AG",4304,torch.uint8),("partial_RS",4096,torch.bfloat16)]:
   inp=torch.empty((n if kind=="packet_AG" else total,h),device=dev,dtype=dtype)
   output=torch.empty((total if kind=="packet_AG" else n,h),device=dev,dtype=dtype)
   def operation():
    if kind=="packet_AG":
     if uniform:comm.all_gather(output,inp)
     else:comm.all_gatherv(output,inp,list(counts))
    elif uniform:comm.reduce_scatter(output,inp)
    else:comm.reduce_scatterv(output,inp,list(counts))
   inp.zero_();torch.cuda.synchronize()
   with torch.cuda.stream(stream):operation()
   stream.synchronize();g=torch.cuda.CUDAGraph()
   with torch.cuda.graph(g,stream=stream):operation()
   checks=[]
   for gen in range(2):
    def vals(who,rows):
     x=torch.arange(rows*h,dtype=torch.int64).view(rows,h)
     return ((x*13+who*31+gen*17)%256).to(torch.uint8) if kind=="packet_AG" else (((x*13+who*7+gen*17)%63-31).float()/32).to(torch.bfloat16)
    cpu=vals(rank,inp.shape[0]);inp.copy_(cpu);before=inp.clone()
    if kind=="packet_AG":oracle=torch.cat([vals(who,c) for who,c in enumerate(counts)]).to(dev)
    else:
     off=sum(counts[:rank]);oracle=sum(vals(who,total)[off:off+n].float() for who in range(4)).to(dtype).to(dev)
    torch.cuda.synchronize()
    for mode in ["eager","graph"]:
     with torch.cuda.stream(stream):operation() if mode=="eager" else g.replay()
     stream.synchronize();finite=bool(torch.isfinite(output).all());exact=bool(torch.equal(output,oracle));immutable=bool(torch.equal(inp,before))
     if kind=="partial_RS":rel=float((output.float()-oracle.float()).norm()/oracle.float().norm().clamp_min(1e-12))
     else:rel=0.0 if exact else 1.0
     passed=finite and immutable and rel<=0.03
     checks.append({"generation":gen,"mode":mode,"finite":finite,"input_immutable":immutable,"byte_exact":exact,"relL2":rel,"passed":passed})
   flags=[None]*4;dist.all_gather_object(flags,all(x["passed"] for x in checks));assert all(flags)
   def timed(fn):
    torch.cuda.synchronize();dist.barrier()
    with torch.cuda.stream(stream):
     for _ in range(5):fn()
     a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record()
     for _ in range(30):fn()
     b.record()
    b.synchronize();v=a.elapsed_time(b)*1000/30;allv=[None]*4;dist.all_gather_object(allv,v);return max(allv)
   times={mode:[timed(operation if mode=="eager" else g.replay) for _ in range(3)] for mode in ["eager","graph"]}
   row={"rank":rank,"counts":counts,"kind":kind,"bytes_per_row":h*inp.element_size(),"checks":checks,"times_us":times,"passed":True};records.append(row)
   with (out/("rank"+str(rank)+".jsonl")).open("a") as f:f.write(json.dumps(row)+"\n")
   if rank==0:print(json.dumps({"counts":counts,"kind":kind,"times_us":times}),flush=True)
   del g,inp,output,oracle;torch.cuda.synchronize();dist.barrier()
 gathered=[None]*4;dist.all_gather_object(gathered,records)
 if rank==0:
  with (out/"summary.json").open("x") as f:json.dump({"passed":True,"protocol":os.environ.get("NCCL_PROTO"),"channels":os.environ.get("NCCL_MAX_NCHANNELS"),"physical_GPUs":[0,1,2,3],"standalone_only":True,"full_model_qualified":False,"records_by_rank":gathered},f,indent=2)
 dist.barrier();dist.destroy_process_group()
if __name__=="__main__":main()
