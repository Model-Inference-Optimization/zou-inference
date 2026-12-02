from pathlib import Path
import os,json
from c64_humming.extension import HummingWorkerExtension
R=Path(__file__).resolve().parents[3]
class HummingServiceExtension(HummingWorkerExtension):
 def humming_metadata(self,label):
  import torch
  from vllm.distributed import get_dp_group,get_tp_group,get_ep_group
  dp,tp,ep=get_dp_group(),get_tp_group(),get_ep_group();mr=self.model_runner;rows=[]
  for name,layer in mr.model.named_modules():
   kernel=getattr(getattr(layer,'quant_method',None),'moe_kernel',None);ex=getattr(kernel,'fused_experts',None)
   if ex is not None:
    cfg=ex.moe_config;pc=cfg.moe_parallel_config;hs=getattr(ex,'humming_configs',{})
    schemas={k:{'a_dtype':str(v.a_dtype),'b_dtype':str(v.b_dtype),'input_group':v.input_scale_group_size,'weight_group':v.weight_scale_group_size,'num_experts':v.num_experts,'shape_n':v.shape_n,'shape_k':v.shape_k,'c_dtype':str(v.c_dtype),'pad_n':v.pad_shape_n,'pad_k':v.pad_shape_k} for k,v in hs.items()}
    mapping=getattr(layer,'expert_map',None)
    rows.append({'name':name,'class':type(ex).__name__,'module':type(ex).__module__,'pf':type(kernel.prepare_finalize).__name__,'localE':cfg.num_local_experts,'globalE':cfg.num_experts,'I':cfg.intermediate_size_per_partition,'topk':cfg.experts_per_token,'tp':pc.tp_size,'dp':pc.dp_size,'ep':pc.ep_size,'useEP':pc.use_ep,'clamp':ex.activation_config.clamp_limit,'humming_configs':schemas,'deferred_quant':ex.expects_unquantized_inputs,'owned_global_experts':None if mapping is None else torch.nonzero(mapping>=0).flatten().cpu().tolist()})
  rec={'rank':dp.rank_in_group,'physical_gpu':int(os.environ['CUDA_VISIBLE_DEVICES'].split(',')[torch.cuda.current_device()]),'dp':dp.world_size,'tp':tp.world_size,'ep':ep.world_size,'graphs':mr.cudagraph_manager._graphs_captured,'layers':[mr.model.model.start_layer,mr.model.model.end_layer],'backends':rows,'loadedGiB':mr.model_memory_usage/1024**3,'KVGiB':self.available_kv_cache_memory_bytes/1024**3,'status':self.task3_execution_pipeline_status()}
  out=R/'results'/os.environ['SYN_HUMMING_RUN_ID']/('metadata-'+label);out.mkdir(exist_ok=True)
  with (out/f'rank{dp.rank_in_group}.json').open('x') as f:json.dump(rec,f,indent=2)
  return {'rank':dp.rank_in_group,'metadata_file':str(out/f'rank{dp.rank_in_group}.json')}
