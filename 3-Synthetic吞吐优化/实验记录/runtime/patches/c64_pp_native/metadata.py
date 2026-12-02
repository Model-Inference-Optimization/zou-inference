"""Metadata-only native PP worker extension. Import is inert; no model changes."""
from pathlib import Path
import datetime,json,os
ROOT=Path(__file__).resolve().parents[3]
class PPMetadataExtension:
 def pp_native_metadata(self,label="startup-001"):
  if not label or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in label):raise ValueError("invalid evidence label")
  import torch
  from vllm.distributed import get_pp_group,get_tp_group,get_dp_group,get_ep_group
  pc=self.vllm_config.parallel_config;sc=self.vllm_config.scheduler_config
  assert pc.pipeline_parallel_size==4 and pc.tensor_parallel_size==pc.data_parallel_size==1
  assert not pc.enable_expert_parallel and not pc.use_ubatching
  assert os.environ.get("CUDA_VISIBLE_DEVICES")=="0,1,2,3"
  assert os.environ.get("TASK4_RUNTIME")=="0" and not any(k.startswith("TASK3_") for k in os.environ)
  mr=self.model_runner;model=mr.model;inner=model.model
  pp,tp,dp,ep=get_pp_group(),get_tp_group(),get_dp_group(),get_ep_group()
  spec=mr.speculator;draft=getattr(spec,"model",None)
  def model_summary(m):
   if m is None:return None
   inner=getattr(m,"model",m)
   storages={}
   for t in list(m.parameters())+list(m.buffers()):
    if t.device.type=="cuda" and t.numel():
     s=t.untyped_storage();storages[(str(t.device),s.data_ptr())]=s.nbytes()
   caches=[]
   for name,mod in m.named_modules():
    c=getattr(mod,"kv_cache",None)
    if isinstance(c,torch.Tensor) and c.numel():caches.append({'layer':name,'dtype':str(c.dtype),'shape':list(c.shape),'stride':list(c.stride())})
   experts=[]
   for name,mod in m.named_modules():
    if hasattr(mod,'_quant_mode') or hasattr(mod,'_source_format'):
     experts.append({'name':name,'class':type(mod).__module__+'.'+type(mod).__qualname__,'quant_mode':getattr(mod,'_quant_mode',None),'source_format':getattr(mod,'_source_format',None)})
   return {'class':type(m).__module__+'.'+type(m).__qualname__,'start_layer':getattr(inner,'start_layer',None),'end_layer':getattr(inner,'end_layer',None),'aux_hidden_layers':list(getattr(inner,'aux_hidden_state_layers',())),'num_layers':len(getattr(inner,'layers',[])),'cuda_unique_storage_bytes':sum(storages.values()),'cache_layers':caches,'moe_backends':experts}
  cg=getattr(mr,'cudagraph_manager',None)
  graphs=None if cg is None else {'mode':str(cg.cudagraph_mode),'captured':cg._graphs_captured,'descriptors':{str(k):[{'tokens':x.num_tokens,'requests':x.num_reqs,'query':x.max_query_len,'ubatches':x.num_ubatches} for x in xs] for k,xs in cg._capture_descs.items()}}
  record={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'label':label,'pid':os.getpid(),'physical_gpu':torch.cuda.current_device(),'device':str(self.device),'pp_rank':pp.rank_in_group,'tp_rank':tp.rank_in_group,'dp_rank':dp.rank_in_group,'group_sizes':{'pp':pp.world_size,'tp':tp.world_size,'dp':dp.world_size,'ep':ep.world_size},'runner':type(mr).__module__+'.'+type(mr).__qualname__,'max_num_seqs':sc.max_num_seqs,'max_num_batched_tokens':sc.max_num_batched_tokens,'async_scheduling':sc.async_scheduling,'cache_dtype_config':self.vllm_config.cache_config.cache_dtype,'target':model_summary(model),'draft':model_summary(draft),'speculator':None if spec is None else type(spec).__module__+'.'+type(spec).__qualname__,'graphs':graphs,'memory':{'allocated':torch.cuda.memory_allocated(),'reserved':torch.cuda.memory_reserved()},'algorithms_modified':False}
  assert (spec is not None)==pp.is_last_rank
  directory=ROOT/'results/pp4-k4-001'/('metadata-'+label);directory.mkdir(exist_ok=True)
  path=directory/('rank'+str(pp.rank_in_group)+'.json')
  with path.open('x') as f:json.dump(record,f,indent=2)
  return record
