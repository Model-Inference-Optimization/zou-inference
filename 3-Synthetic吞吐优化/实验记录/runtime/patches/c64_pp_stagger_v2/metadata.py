"""Metadata-only native PP worker extension. Import is inert; no model changes."""
from pathlib import Path
import datetime,json,os
ROOT=Path(__file__).resolve().parents[3]
NATIVE_SOURCE_SHA256='6db441e2e26f5ee03d07c596c2770df5106bd48de12b691a98bde5be9081c8a3'
class PPWorkspaceExtension:
 def init_worker_extension(self):
  assert os.environ.get('C64_PP_RUN') in ('pp4-k4-observe-001','pp4-k4-stagger-002')
  import hashlib
  from c64_pp_workspace.capacity import workspace_capacity
  import vllm.models.deepseek_v4.nvidia.flashinfer_sparse as native
  from vllm.distributed import get_pp_group
  pc=self.vllm_config.parallel_config;sc=self.vllm_config.scheduler_config;mc=self.vllm_config.model_config;sp=self.vllm_config.speculative_config;hf=mc.hf_config
  assert pc.pipeline_parallel_size==4 and pc.tensor_parallel_size==pc.data_parallel_size==1
  assert not pc.enable_expert_parallel and not pc.use_ubatching
  assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3' and os.environ.get('TASK4_RUNTIME')=='0'
  assert not any(k.startswith('TASK3_') for k in os.environ)
  assert sp.method=='dspark' and sp.num_speculative_tokens==4
  assert hf.num_attention_heads==64 and hf.head_dim==512 and hf.sliding_window==128 and hf.index_topk==512
  assert sc.max_num_seqs==64 and sc.max_num_batched_tokens==8576 and mc.max_model_len==327680
  source=Path(native.__file__);digest=hashlib.sha256(source.read_bytes()).hexdigest()
  assert digest==NATIVE_SOURCE_SHA256,('native allocator source drifted',digest)
  assert native._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE==128*1024*1024
  assert not native._flashinfer_dsv4_workspace_by_device,'workspace already allocated; refuse late resize'
  capacity=workspace_capacity(max_requests=sc.max_num_seqs,speculative_tokens=sp.num_speculative_tokens,heads=hf.num_attention_heads,window=hf.sliding_window,index_topk=hf.index_topk,max_model_len=mc.max_model_len)
  assert capacity['reserved_bytes']==848*1024*1024
  # Only the original allocator's capacity changes. No replacement of operators,
  # route selection, indices, dtype, KV layout, graph dispatch or numerical math.
  native._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE=capacity['reserved_bytes']
  record={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'pp_rank':get_pp_group().rank_in_group,'native_source':str(source),'native_source_sha256':digest,'old_bytes':128*1024*1024,'capacity':capacity,'cuda_workspace_allocated_by_hook':False,'operator_math_modified':False}
  directory=ROOT/'results'/os.environ['C64_PP_RUN'];directory.mkdir(exist_ok=True)
  with (directory/('workspace-init-rank'+str(get_pp_group().rank_in_group)+'.json')).open('x') as f:json.dump(record,f,indent=2)
  print('[pp4-workspace-capacity] '+json.dumps(record),flush=True)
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
  record={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'label':label,'pid':os.getpid(),'physical_gpu':torch.cuda.current_device(),'device':str(self.device),'pp_rank':pp.rank_in_group,'tp_rank':tp.rank_in_group,'dp_rank':dp.rank_in_group,'group_sizes':{'pp':pp.world_size,'tp':tp.world_size,'dp':dp.world_size,'ep':ep.world_size},'runner':type(mr).__module__+'.'+type(mr).__qualname__,'max_num_seqs':sc.max_num_seqs,'max_num_batched_tokens':sc.max_num_batched_tokens,'async_scheduling':sc.async_scheduling,'cache_dtype_config':self.vllm_config.cache_config.cache_dtype,'target':model_summary(model),'draft':model_summary(draft),'speculator':None if spec is None else type(spec).__module__+'.'+type(spec).__qualname__,'graphs':graphs,'memory':{'allocated':torch.cuda.memory_allocated(),'reserved':torch.cuda.memory_reserved()},'algorithms_modified':False,'workspace_capacity_bytes':__import__('vllm.models.deepseek_v4.nvidia.flashinfer_sparse',fromlist=['x'])._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE,'workspace_actual_buffers':[{ 'device':str(k),'bytes':t.numel()*t.element_size()} for k,t in __import__('vllm.models.deepseek_v4.nvidia.flashinfer_sparse',fromlist=['x'])._flashinfer_dsv4_workspace_by_device.items()]}
  assert (spec is not None)==pp.is_last_rank
  directory=ROOT/'results'/os.environ['C64_PP_RUN']/('metadata-'+label);directory.mkdir(exist_ok=True)
  path=directory/('rank'+str(pp.rank_in_group)+'.json')
  with path.open('x') as f:json.dump(record,f,indent=2)
  return record
