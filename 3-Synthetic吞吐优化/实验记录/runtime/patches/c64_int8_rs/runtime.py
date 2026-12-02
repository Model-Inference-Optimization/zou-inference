from pathlib import Path
from collections import Counter
import os,json,hashlib,functools,types
R=Path(__file__).resolve().parents[3];STATS=Counter();BUFFERS={};SAMPLES={};INSTALLED=False
def eligible(counts,h,dtype,torch):
 return len(counts)==4 and len(set(counts))==1 and counts[0] in (40,80,160) and h==4096 and dtype==torch.bfloat16

def install(worker):
 global INSTALLED
 assert not INSTALLED and os.environ.get('TASK3_C64_INT8_RS')=='1' and os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3'
 gate=json.loads((R/'results/int8-rs-gate-001/summary.json').read_text());assert gate['passed'] and len(gate['records_by_rank'])==4
 pins=json.loads(Path(__file__).with_name('sources.json').read_text())
 for path,digest in pins.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
 import torch
 from vllm.distributed import get_ep_group,get_dp_group
 from vllm.v1.worker.ubatching import dbo_current_ubatch_id
 from .kernels import reduce_scatterv,WIDTH
 p=worker.vllm_config.parallel_config;assert (p.tensor_parallel_size,p.data_parallel_size,p.enable_expert_parallel)==(1,4,True)
 comms=list({id(g.device_communicator.pynccl_comm):g.device_communicator.pynccl_comm for g in [get_dp_group(),get_ep_group()]}.values())
 def bind(comm):
  assert comm.world_size==4 and not comm.disabled
  originals={'v':comm.reduce_scatterv,'uniform':comm.reduce_scatter}
  def run(self,out,inp,sizes,op,stream,kind):
   from torch.distributed import ReduceOp
   op=ReduceOp.SUM if op is None else op
   native=originals[kind];uniform=kind=='uniform';capturing=torch.cuda.is_current_stream_capturing()
   valid=op==ReduceOp.SUM and inp.ndim==2 and inp.is_contiguous() and out.is_contiguous() and out.dtype==inp.dtype and inp.device==out.device==self.device and eligible(sizes,inp.shape[1],inp.dtype,torch)
   if not valid:
    STATS['fallback']+=1
    return native(out,inp,op,stream) if uniform else native(out,inp,sizes,op,stream)
   assert inp.shape[0]==sum(sizes) and out.shape==(sizes[self.rank],4096)
   stream=stream or torch.cuda.current_stream();slot=(id(self),stream.cuda_stream,dbo_current_ubatch_id(),tuple(sizes),capturing)
   if slot not in BUFFERS:
    with torch.cuda.stream(stream):BUFFERS[slot]=(torch.empty((sum(sizes),WIDTH),dtype=torch.uint8,device=self.device),torch.empty((4*sizes[self.rank],WIDTH),dtype=torch.uint8,device=self.device))
   packed,received=BUFFERS[slot]
   with torch.cuda.stream(stream):reduce_scatterv(self,inp,out,received,tuple(sizes),stream,packed)
   STATS['capture_int8_calls' if capturing else 'eager_int8_calls']+=1
   if capturing:
    key=tuple(sizes)
    # Retain live graph-owned storage; offline RPC clones it only after all model requests finish.
    # No additional GPU work is inserted into model or timed graph.
    if len(SAMPLES.get(key,[]))<2:SAMPLES.setdefault(key,[]).append((comm,inp,originals))
   return None
  def rs(self,out,inp,op=None,stream=None):
   n=inp.shape[0]//4 if inp.ndim else 0;return run(self,out,inp,[n]*4,op,stream,'uniform')
  def rsv(self,out,inp,sizes,op=None,stream=None):return run(self,out,inp,list(sizes),op,stream,'v')
  comm.reduce_scatter=types.MethodType(rs,comm);comm.reduce_scatterv=types.MethodType(rsv,comm)
 for comm in comms:bind(comm)
 INSTALLED=True;return status()
def status():return {'installed':INSTALLED,'counts':dict(STATS),'sample_shapes':{str(k):len(v) for k,v in SAMPLES.items()},'buffers':len(BUFFERS),'eligible':'uniform40,80,160rows/rank BF16H4096 SUM','quantization':'INT8 symmetric per128 dynamicFP32scale,FP32sum','full_model_quality_established':False}
def audit(label):
 import torch
 from vllm.distributed import get_dp_group
 from .kernels import reduce_scatterv,WIDTH
 group=get_dp_group();rank=group.rank_in_group;torch.cuda.synchronize();rows=[]
 for counts,items in sorted(SAMPLES.items()):
  for index,(comm,live,native) in enumerate(items):
   x=live.clone();n=counts[rank];out=torch.empty((n,4096),dtype=torch.bfloat16,device=x.device);ref=torch.empty_like(out);packed=torch.empty((sum(counts),WIDTH),dtype=torch.uint8,device=x.device);recv=torch.empty((4*n,WIDTH),dtype=torch.uint8,device=x.device)
   native['uniform'](ref,x);reduce_scatterv(comm,x,out,recv,counts,packed=packed);torch.cuda.synchronize()
   a=out.float().flatten();b=ref.float().flatten();rel=float((a-b).norm()/b.norm().clamp_min(1e-20));cos=float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-20)) if bool(torch.count_nonzero(b)) else float(torch.equal(out,ref));nz=int(torch.count_nonzero(x));rows.append({'counts':counts,'index':index,'input_nonzero':nz,'relL2':rel,'cosine':cos,'finite':bool(torch.isfinite(a).all()),'passed':nz>0 and bool(torch.isfinite(a).all()) and rel<=.03 and cos>=.999})
 rec={'rank':rank,'pid':os.getpid(),'state':status(),'samples':rows,'passed':len(rows)>0 and all(x['passed'] for x in rows),'same_actual_model_partial_input':True,'full_model_quality_established':False}
 folder=R/'results'/os.environ['SYN_INT8_RUN']/('partial-audit-'+label);folder.mkdir(exist_ok=True)
 with (folder/f'rank{rank}.json').open('x') as f:json.dump(rec,f,indent=2)
 return rec
