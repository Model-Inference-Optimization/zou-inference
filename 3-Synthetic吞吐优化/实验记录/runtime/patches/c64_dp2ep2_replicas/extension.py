from pathlib import Path
import os,json,hashlib
R=Path(__file__).resolve().parents[3];RUN='true-replicas-dp2ep2-k4-001'
class DP2EP2ReplicaExtension:
 def init_worker_extension(self):
  from c64_dp2ep2_replicas.adapter import install
  install()
  from vllm.distributed import get_tp_group
  import vllm.models.deepseek_v4.nvidia.flashinfer_sparse as native
  from c64_true_replicas_002.capacity import workspace_capacity
  p=self.vllm_config.parallel_config;s=self.vllm_config.scheduler_config
  assert (p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)==(1,2,1)
  assert p.enable_expert_parallel and not p.enable_dbo
  index=int(os.environ['TASK4_REPLICA_INDEX']);assert index in (0,1)
  assert os.environ['CUDA_VISIBLE_DEVICES']==('0,1' if index==0 else '2,3')
  assert hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()=='6db441e2e26f5ee03d07c596c2770df5106bd48de12b691a98bde5be9081c8a3'
  assert native._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE==128*1024**2 and not native._flashinfer_dsv4_workspace_by_device
  cap=workspace_capacity(max_requests=32,speculative_tokens=4,heads=64,window=128,index_topk=512,max_model_len=327680)
  native._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE=cap['reserved_bytes']
  dest=R/'results'/RUN/f'replica{index}'/f'workspace-init-dp{self.vllm_config.parallel_config.data_parallel_rank}.json'
  with dest.open('x') as f:json.dump({'capacity':cap,'math_changed':False},f,indent=2)
 def dp2ep2_metadata(self,label):
  import torch
  from vllm.distributed import get_tp_group,get_dp_group,get_pp_group
  mr=self.model_runner;index=int(os.environ['TASK4_REPLICA_INDEX']);tp=get_tp_group();dp=get_dp_group();p=self.vllm_config.parallel_config
  row={'replica':index,'pid':os.getpid(),'physical_gpu':int(os.environ['CUDA_VISIBLE_DEVICES'].split(',')[get_dp_group().rank_in_group]),'tp_rank':tp.rank_in_group,'tp_world':tp.world_size,'dp_world':dp.world_size,'dp_rank':dp.rank_in_group,'pp_world':get_pp_group().world_size,'loaded_bytes':mr.model_memory_usage,'available_KV_bytes':self.available_kv_cache_memory_bytes,'graph_captured':mr.cudagraph_manager._graphs_captured,'num_layers':len(mr.model.model.layers),'start_layer':mr.model.model.start_layer,'end_layer':mr.model.model.end_layer,'backends':[]}
  for name,layer in mr.model.named_modules():
   quant=getattr(layer,'quant_method',None);kernel=getattr(quant,'moe_kernel',None);experts=getattr(kernel,'fused_experts',None)
   if experts is not None:
    pc=experts.moe_config.moe_parallel_config;row['backends'].append({'layer':name,'tp':pc.tp_size,'dp':pc.dp_size,'ep':pc.ep_size,'use_ep':pc.use_ep,'sp':pc.sp_size,'localE':experts._task3_local_e,'globalE':experts._task3_global_e,'class':type(experts).__name__,'pf':type(kernel.prepare_finalize).__name__,'pf_reduced':kernel.output_is_reduced(),'quant':experts._quant_mode,'skip_final_AR':layer.moe_config.skip_final_all_reduce})
  d=R/'results'/RUN/f'replica{index}'/('metadata-'+label);d.mkdir(exist_ok=True)
  with (d/f'dp{dp.rank_in_group}.json').open('x') as f:json.dump(row,f,indent=2)
  return row
