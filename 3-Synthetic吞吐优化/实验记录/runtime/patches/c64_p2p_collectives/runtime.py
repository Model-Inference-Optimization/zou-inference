"""Fresh-worker small nonuniform BF16 EP reduce-scatter. Native graphs kept."""
from pathlib import Path
from collections import Counter
import os,json,hashlib,functools,types
R=Path(__file__).resolve().parents[3]
STATS=Counter();BUFFERS={};INSTALLED=False;AUDIT=False;SAMPLES=[]
def eligible(counts,h,dtype,torch):
 return len(counts)==4 and all(type(n)is int and 40<=n<=160 for n in counts) and 80*max(counts)<=23*sum(counts) and len(set(counts))>1 and h==4096 and dtype==torch.bfloat16

def install(worker):
 global INSTALLED
 assert not INSTALLED and os.environ.get('TASK3_C64_P2P_RS')=='1'
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3'
 gate=json.loads((R/'results/p2p-collectives-gate-002/summary.json').read_text())
 launch=json.loads((R/'results/p2p-collectives-gate-002/launch.json').read_text())
 assert gate['passed'] and len(gate['records_by_rank'])==4
 assert hashlib.sha256(Path(__file__).with_name('kernels.py').read_bytes()).hexdigest()==launch['sources']['kernels.py']
 import torch
 from vllm.distributed import get_ep_group,get_dp_group
 from vllm.v1.worker.ubatching import dbo_current_ubatch_id
 from .kernels import reduce_scatterv
 p=worker.vllm_config.parallel_config
 assert (p.tensor_parallel_size,p.data_parallel_size,p.enable_expert_parallel)==(1,4,True)
 pins=json.loads(Path(__file__).with_name('source-pins.json').read_text())
 for path,digest in pins.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,'source drift:'+path
 groups=[get_dp_group(),get_ep_group()]
 comms=list({id(g.device_communicator.pynccl_comm):g.device_communicator.pynccl_comm for g in groups}.values())
 def bind(comm):
  assert comm.world_size==4 and not comm.disabled
  native=comm.reduce_scatterv
  assert native.__func__.__module__=='vllm.distributed.device_communicators.pynccl'
  @functools.wraps(native)
  def wrapper(self,output_tensor,input_tensor,sizes,op=None,stream=None):
   from torch.distributed import ReduceOp
   if op is None:op=ReduceOp.SUM
   capturing=torch.cuda.is_current_stream_capturing()
   valid=(op==ReduceOp.SUM and input_tensor.ndim==2 and input_tensor.is_contiguous() and output_tensor.is_contiguous() and output_tensor.dtype==input_tensor.dtype and input_tensor.device==self.device and output_tensor.device==self.device and eligible(sizes,input_tensor.shape[1],input_tensor.dtype,torch))
   if capturing or not valid:
    STATS['fallback_capture' if capturing else 'fallback_shape']+=1
    return native(output_tensor,input_tensor,sizes,op,stream)
   assert input_tensor.shape[0]==sum(sizes) and output_tensor.shape==(sizes[self.rank],4096)
   stream=stream or torch.cuda.current_stream();slot=(id(self),stream.cuda_stream,dbo_current_ubatch_id())
   if slot not in BUFFERS:BUFFERS[slot]=torch.empty((4*160,4096),dtype=torch.bfloat16,device=self.device)
   buffer=BUFFERS[slot][:4*sizes[self.rank]]
   reference=None
   if AUDIT:
    reference=torch.empty_like(output_tensor);native(reference,input_tensor,sizes,op,stream)
   with torch.cuda.stream(stream):reduce_scatterv(self,input_tensor,output_tensor,buffer,tuple(sizes),stream)
   STATS['p2p_calls']+=1
   if reference is not None and len(SAMPLES)<24:
    # Retained device snapshots inspected only by an idle RPC, not in model execution.
    with torch.cuda.stream(stream):SAMPLES.append((output_tensor.clone(),reference.clone(),list(sizes),slot))
   return None

  comm.reduce_scatterv=types.MethodType(wrapper,comm)
 for comm in comms:bind(comm)
 INSTALLED=True
 return status()

def status():return {'installed':INSTALLED,'counts':dict(STATS),'audit':AUDIT,'samples':len(SAMPLES),'buffers':len(BUFFERS),'range':'nonuniform,allpositive,localrows<=160,BF16,H4096,SUM','capture':'native','full_model_quality_established':False}
def set_audit(enabled):
 global AUDIT
 AUDIT=bool(enabled);return status()
def audit_results():
 import torch
 torch.cuda.synchronize();rows=[]
 for cand,ref,counts,slot in SAMPLES:
  a=cand.float().flatten();b=ref.float().flatten();rel=float((a-b).norm()/b.norm().clamp_min(1e-20));cos=float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-20)) if bool(torch.count_nonzero(b)) else float(torch.equal(a,b))
  rows.append({'counts':counts,'slot':slot,'relL2':rel,'cosine':cos,'finite':bool(torch.isfinite(a).all()),'passed':bool(torch.isfinite(a).all()) and rel<=.03 and cos>=.999})
 return {'state':status(),'samples':rows,'passed':len(rows)>0 and all(x['passed'] for x in rows)}
