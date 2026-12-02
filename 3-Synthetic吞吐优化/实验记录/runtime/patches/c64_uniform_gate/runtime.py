"""Diagnostic-only identical-input full-model graph comparison. No score path."""
from pathlib import Path
from dataclasses import replace
import functools,hashlib,json,os,time
STATE={"armed":False,"completed":0,"installation":False}
ROOT=Path(__file__).resolve().parents[3]

def install(worker):
 import torch
 from vllm.v1.worker.gpu import cudagraph_utils as cg,model_runner as mr
 from uniform_k4_dbo.runtime import MANAGERS
 if STATE["installation"]:raise RuntimeError("Fresh gate worker required")
 runner=worker.model_runner
 assert getattr(runner,"model",None) is None and getattr(runner,"cudagraph_manager",None) is None
 assert os.environ["CUDA_VISIBLE_DEVICES"]=="0,1,2,3"
 native_inputs=mr.GPUModelRunner.prepare_inputs
 native_attn=mr.GPUModelRunner.prepare_attn
 native_run=cg.ModelCudaGraphManager.run_fullgraph
 @functools.wraps(native_inputs)
 def inputs(self,*args,**kwargs):
  batch=native_inputs(self,*args,**kwargs)
  if self is runner:STATE["input_batch"]=batch
  return batch
 @functools.wraps(native_attn)
 def attn(self,batch):
  result=native_attn(self,batch)
  if self is runner:STATE["attn_inputs"]=result
  return result
 @functools.wraps(native_run)
 def run(manager,desc):
  if (not STATE["armed"] or manager is not runner.cudagraph_manager
      or desc.num_ubatches!=2):return native_run(manager,desc)
  STATE["armed"]=False
  return compare(worker,manager,desc,native_run)
 mr.GPUModelRunner.prepare_inputs=inputs;mr.GPUModelRunner.prepare_attn=attn
 cg.ModelCudaGraphManager.run_fullgraph=run
 STATE.update(installation=True,worker=worker)
 return public()

def public():
 return {k:v for k,v in STATE.items() if k in ("armed","completed","installation","last_record","gate_error")}

def arm(label):
 import re
 if not re.fullmatch(r"[a-z0-9-]{1,40}",label):raise ValueError("Invalid label")
 if STATE["armed"]:raise RuntimeError("Gate already armed")
 STATE.update(armed=True,label=label)
 return public()

def clone_output(x):
 import torch
 if isinstance(x,torch.Tensor):return x.detach().clone()
 if isinstance(x,tuple):return tuple(clone_output(v) for v in x)
 if isinstance(x,list):return [clone_output(v) for v in x]
 raise TypeError(type(x).__name__)

def tensors(x,prefix="output"):
 import torch
 if isinstance(x,torch.Tensor):return [(prefix,x)]
 out=[]
 for i,v in enumerate(x):out.extend(tensors(v,prefix+"/"+str(i)))
 return out

def metrics(a,b):
 import torch
 aa,bb=a.float(),b.float();diff=(aa-bb).abs()
 denom=torch.linalg.vector_norm(aa).clamp_min(1e-12)
 return {"shape":list(a.shape),"finite":bool(torch.isfinite(aa).all() and torch.isfinite(bb).all()),
   "max_abs":float(diff.max()),"relative_l2":float(torch.linalg.vector_norm(aa-bb)/denom),
   "cosine":float(torch.nn.functional.cosine_similarity(aa.flatten(),bb.flatten(),dim=0)),
   "exact_fraction":float((a==b).float().mean())}

def compare(worker,manager,desc,native_run):
 import torch
 from vllm.distributed import get_dp_group
 from vllm.config import CUDAGraphMode
 from vllm.v1.worker.gpu.dp_utils import DPSyncState
 batch=STATE["input_batch"];blocks,slots=STATE["attn_inputs"];runner=worker.model_runner
 n=desc.num_reqs;nt=desc.num_tokens
 assert desc.uniform_token_count==5 and desc.max_query_len==5 and nt==n*5
 assert batch.num_reqs==n and batch.num_tokens==nt and batch.num_tokens_after_padding==nt
 assert not batch.has_prefill and batch.max_query_len==5
 assert all(int(x)==5 for x in batch.num_scheduled_tokens)
 assert runner.model_state.rope_state is None and runner.pcp_manager is None
 reference=manager.dispatch(n,nt,5,0,max_query_len=5,num_ubatches=1)
 assert reference.cg_mode==CUDAGraphMode.FULL and reference.num_ubatches==1 and reference.num_tokens==nt
 assert reference in manager.graphs and desc in manager.graphs
 dp=get_dp_group();rank=dp.rank_in_group
 # Clone every unique physical KV backing storage, including aliased compressor
 # state pages. CPU snapshots avoid exhausting HBM. No weights are copied.
 torch.cuda.synchronize()
 storages={}
 for tensor in runner.kv_caches:
  st=tensor.untyped_storage();key=(st.data_ptr(),st.nbytes())
  if key in storages:continue
  view=torch.empty(0,dtype=torch.uint8,device=tensor.device).set_(st,0,(st.nbytes(),),(1,))
  storages[key]=(view,view.cpu())
 assert storages
 input_snapshot={name:getattr(batch,name).detach().clone() for name in ("input_ids","positions","query_start_loc","seq_lens","is_padding","idx_mapping")}
 def barrier():
  t=torch.ones(1,device="cpu",dtype=torch.int32);dp.cpu_all_reduce_(t);assert int(t)==4
 def restore():
  for view,snapshot in storages.values():view.copy_(snapshot,non_blocking=False)
  torch.cuda.synchronize();barrier()
 def execute(which):
  restore()
  for name,old in input_snapshot.items():assert torch.equal(getattr(batch,name),old),name
  if which.num_ubatches==2:
   sync=DPSyncState(num_tokens_across_dp=torch.full((4,),nt,dtype=torch.int32),uniform_token_count=5,max_query_len=5,eager=False,num_reqs=n)
   runner.ubatch_runner.prepare(batch,blocks,slots,which,sync,for_capture=False)
  else:
   # The native varlen graph pads requests to32, while the new uniform
   # descriptor has exactly n. Rebuild the same native padded metadata;
   # real tokens/KV/positions remain byte-identical.
   import numpy as np
   padded=which.num_reqs
   qsl_np=np.full(padded+1,nt,dtype=np.int32);qsl_np[:n+1]=batch.query_start_loc_np
   seq_upper=torch.zeros(padded,dtype=torch.int32);seq_upper[:n]=batch.seq_lens_cpu_upper_bound
   reference_batch=replace(batch,num_reqs_after_padding=padded,
    query_start_loc=runner.input_buffers.query_start_loc[:padded+1],query_start_loc_np=qsl_np,
    seq_lens=runner.input_buffers.seq_lens[:padded],seq_lens_cpu_upper_bound=seq_upper)
   reference_blocks,reference_slots=runner.prepare_attn(reference_batch)
   runner.model_state.prepare_attn(reference_batch,which.cg_mode,reference_blocks,reference_slots,runner.attn_groups,runner.kv_cache_config,for_capture=False)
  torch.cuda.synchronize();barrier();start=time.perf_counter()
  result=clone_output(native_run(manager,which));torch.cuda.synchronize();elapsed=time.perf_counter()-start
  hidden=result[0] if isinstance(result,tuple) else result
  # Logits for all five actual target positions, not autoregressive responses.
  logits=runner.model_state.compute_sample_logits(hidden[:nt]).detach().clone()
  torch.cuda.synchronize()
  return result,logits,elapsed
 results={}
 for label,which in [("A0",reference),("A1",reference),("B0",desc),("B1",desc)]:
  results[label]=execute(which)
 comparisons={}
 for a,b in [("A0","A1"),("B0","B1"),("A0","B0"),("A1","B1")]:
  pairs={}
  for (name,x),(name2,y) in zip(tensors(results[a][0]),tensors(results[b][0]),strict=True):
   assert name==name2;pairs[name]=metrics(x,y)
  pairs["logits"]=metrics(results[a][1],results[b][1])
  pairs["logits"]["argmax_agreement"]=float((results[a][1].argmax(-1)==results[b][1].argmax(-1)).float().mean())
  comparisons[a+"-"+b]=pairs
 # Screening limits specified in advance; passing this bounded diagnostic is
 # neither comprehensive model accuracy nor acceptance-rate equivalence.
 passed=all(v["finite"] and v["relative_l2"]<=0.01 and v["cosine"]>=0.9999
            for k,p in comparisons.items() for v in p.values())
 passed=passed and all(comparisons[k]["logits"]["argmax_agreement"]>=0.99 for k in ["A0-B0","A1-B1"])
 record={"rank":rank,"requests":n,"tokens":nt,"label":STATE["label"],"same_actual_inputs":True,
  "all_KV_backing_storage_restored_each_arm":True,"snapshot_bytes":sum(k[1] for k in storages),
  "snapshot_storages":len(storages),"comparisons":comparisons,"model_forward_seconds":{k:v[2] for k,v in results.items()},
  "passed_bounded_numerical_screen":passed,"full_model_quality_established":False,
  "input_sha256":{k:hashlib.sha256(v.cpu().numpy().tobytes()).hexdigest() for k,v in input_snapshot.items()},
  "tolerance":{"relative_l2_max":0.01,"cosine_min":0.9999,"cross_logits_argmax_min":0.99}}
 directory=ROOT/"results"/os.environ["SYN_UNIFORM_GATE_SERVICE"]/"tensor-gate";directory.mkdir(exist_ok=True)
 path=directory/(STATE["label"]+"-rank"+str(rank)+".json")
 with path.open("x") as f:json.dump(record,f,indent=2)
 STATE.update(completed=STATE["completed"]+1,last_record=str(path))
 # Restore once more and return a fresh candidate result for the actual request.
 # Scheduler, sampler and drafter state are advanced only by the caller.
 restore();sync=DPSyncState(num_tokens_across_dp=torch.full((4,),nt,dtype=torch.int32),uniform_token_count=5,max_query_len=5,eager=False,num_reqs=n)
 runner.ubatch_runner.prepare(batch,blocks,slots,desc,sync,for_capture=False)
 result=native_run(manager,desc)
 return result
