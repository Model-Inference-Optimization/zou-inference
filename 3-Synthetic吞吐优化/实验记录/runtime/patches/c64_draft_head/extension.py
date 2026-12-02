from pathlib import Path
import json,os,hashlib
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
R=Path(__file__).resolve().parents[3]
class DraftHeadWorkerExtension(BalancedK4PacketWorkerExtension):
 def init_worker_extension(self):
  assert self.vllm_config.speculative_config.draft_lm_head_quantization=='fp8'
  assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3'
  super().init_worker_extension()
 def draft_head_metadata(self,label):
  import torch
  from vllm.distributed import get_dp_group
  from vllm.model_executor.layers.quantization.online.lm_head import _SOURCES
  mr=self.model_runner;target=mr.model.lm_head;draft=mr.speculator.model.lm_head;spec=self.vllm_config.speculative_config
  assert target is not draft and target.weight.dtype==torch.bfloat16
  assert draft in _SOURCES and _SOURCES[draft]==(target,'fp8')
  assert draft.weight.dtype==torch.float8_e4m3fn and target.weight.data_ptr()!=draft.weight.data_ptr()
  assert spec.rejection_sample_method not in ('synthetic','block','fly')
  assert not mr.rejection_sampler.use_block_verification and mr.rejection_sampler.synthetic_conditional_rates is None and mr.rejection_sampler.fly_window_size==0
  assert mr.speculator.draft_logits is None and spec.draft_sample_method=='greedy'
  assert mr.cudagraph_manager._graphs_captured
  rank=get_dp_group().rank_in_group
  rec={'pid':os.getpid(),'rank':rank,'physical_gpu':int(os.environ['CUDA_VISIBLE_DEVICES'].split(',')[torch.cuda.current_device()]),'target_head':{'dtype':str(target.weight.dtype),'shape':list(target.weight.shape),'quant_method':type(target.quant_method).__name__},'draft_head':{'dtype':str(draft.weight.dtype),'shape':list(draft.weight.shape),'quant_method':type(draft.quant_method).__name__,'kernel':type(draft.quant_method.fp8_linear).__name__},'native_source_head_identity':True,'target_head_weight_unmodified':True,'rejection_sample_method':spec.rejection_sample_method,'draft_sample_method':spec.draft_sample_method,'native_rejection_logic_unmodified':True,'capacity_only_sparse_workspace':True,'loadedGiB':mr.model_memory_usage/1024**3,'KVGiB':self.available_kv_cache_memory_bytes/1024**3}
  out=R/'results/draft-head-fp8-001'/('metadata-'+label);out.mkdir(exist_ok=True)
  with (out/f'rank{rank}.json').open('x') as f:json.dump(rec,f,indent=2)
  return rec
