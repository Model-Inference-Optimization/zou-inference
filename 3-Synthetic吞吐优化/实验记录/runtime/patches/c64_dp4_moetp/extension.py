from pathlib import Path
import json,os,hashlib
R=Path(__file__).resolve().parents[3];ID='dp4-moe-tp4-native-001'
class DP4MoETPExtension:
 def init_worker_extension(self):
  import vllm.models.deepseek_v4.nvidia.flashinfer_sparse as native
  from c64_true_replicas_002.capacity import workspace_capacity
  p=self.vllm_config.parallel_config
  assert (p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)==(1,4,1) and not p.enable_expert_parallel and not p.enable_dbo
  assert os.environ['CUDA_VISIBLE_DEVICES']=='0,1,2,3' and os.environ['TASK4_RUNTIME']=='0'
  assert hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()=='6db441e2e26f5ee03d07c596c2770df5106bd48de12b691a98bde5be9081c8a3'
  assert native._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE==128*1024**2 and not native._flashinfer_dsv4_workspace_by_device
  cap=workspace_capacity(max_requests=32,speculative_tokens=4,heads=64,window=128,index_topk=512,max_model_len=327680);native._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE=cap['reserved_bytes']
  with (R/'results'/ID/f'capacity-dp{p.data_parallel_rank}.json').open('x') as f:json.dump(cap,f,indent=2)
 def moetp_metadata(self,label):
  import torch
  from vllm.distributed import get_dp_group,get_tp_group,get_ep_group
  mr=self.model_runner;dp=get_dp_group();tp=get_tp_group();ep=get_ep_group();rows=[]
  for name,layer in mr.model.named_modules():
   kernel=getattr(getattr(layer,'quant_method',None),'moe_kernel',None);ex=getattr(kernel,'fused_experts',None)
   if ex is not None:
    pc=ex.moe_config.moe_parallel_config;prepared=ex._prepared();rows.append({'name':name,'tp':pc.tp_size,'dp':pc.dp_size,'ep':pc.ep_size,'useEP':pc.use_ep,'localE':prepared.num_experts,'I':prepared.intermediate_size,'pf':type(kernel.prepare_finalize).__name__,'class':type(ex).__name__,'quant':ex._quant_mode})
  rec={'rank':dp.rank_in_group,'physical_gpu':int(os.environ['CUDA_VISIBLE_DEVICES'].split(',')[torch.cuda.current_device()]),'dp':dp.world_size,'tp':tp.world_size,'epgroup':ep.world_size,'graphs':mr.cudagraph_manager._graphs_captured,'layers':[mr.model.model.start_layer,mr.model.model.end_layer],'backends':rows,'loadedGiB':mr.model_memory_usage/1024**3,'KVGiB':self.available_kv_cache_memory_bytes/1024**3}
  out=R/'results'/ID/('metadata-'+label);out.mkdir(exist_ok=True)
  with (out/f'rank{dp.rank_in_group}.json').open('x') as f:json.dump(rec,f,indent=2)
  return rec
