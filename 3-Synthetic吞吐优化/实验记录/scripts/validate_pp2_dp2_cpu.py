from pathlib import Path
import os,json,hashlib,datetime,sys,ast
R=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127');ID='pp2-dp2-k4-001';D=R/'results'/ID
c=json.loads((R/'configs'/f'{ID}.json').read_text())
keep={k:os.environ[k] for k in ('HOME','USER','LOGNAME','LANG','LC_ALL','LC_CTYPE','TZ') if k in os.environ};keep.update(c['environment']);keep['HF_HUB_OFFLINE']='1';os.environ.clear();os.environ.update(keep);sys.path.insert(0,str(R/'runtime/patches'))
import torch
assert not torch.cuda.is_initialized()
def forbidden(*a,**kw):raise RuntimeError('CUDA initialization forbidden during PP2 CPU validation')
torch.cuda._lazy_init=forbidden
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
p=make_arg_parser(FlexibleArgumentParser());args=p.parse_args(c['argv'][3:]);args.model=args.model_tag
e=AsyncEngineArgs.from_cli_args(args);v=e.create_engine_config()
pc,sc,sp=v.parallel_config,v.scheduler_config,v.speculative_config
assert (pc.pipeline_parallel_size,pc.data_parallel_size,pc.tensor_parallel_size)==(2,2,1)
assert not pc.enable_expert_parallel and not pc.enable_dbo and not pc.use_ubatching
assert sc.max_num_seqs==32 and sc.max_num_batched_tokens==8576 and sc.async_scheduling
assert v.model_config.max_model_len==327680 and v.cache_config.block_size==256
assert sp.method=='dspark' and sp.num_speculative_tokens==4
assert pc.world_size_across_dp==4 and pc.world_size==2
from vllm.distributed.utils import get_pp_indices
bounds=[get_pp_indices(43,x,2) for x in range(2)];assert bounds==[(0,23),(23,43)]
from c64_pp2.capacity import workspace_capacity
cap=workspace_capacity(max_requests=32,speculative_tokens=4,heads=64,window=128,index_topk=512,max_model_len=327680)
assert cap['reserved_bytes']==432*1024*1024
mapping=[{'dp':d,'pp':p,'local_rank':p,'gpu':pc.get_local_gpu_index(p,dp_local_rank=d),'global_rank':d*pc.world_size+p} for d in range(2) for p in range(2)]
assert [x['gpu'] for x in mapping]==[0,1,2,3]
assert not torch.cuda.is_initialized()
record={'CPU_validated':True,'CUDA_initialized':False,'engine_created':False,'model_created':False,'gpu_allocated':False,'config_sha256':hashlib.sha256((R/'configs'/f'{ID}.json').read_bytes()).hexdigest(),'topology':{'pp':pc.pipeline_parallel_size,'dp':pc.data_parallel_size,'tp':pc.tensor_parallel_size,'EP_enabled':pc.enable_expert_parallel,'DBO_enabled':pc.enable_dbo,'world_size':pc.world_size,'world_size_across_dp':pc.world_size_across_dp,'data_parallel_size_local':pc.data_parallel_size_local},'layer_bounds':bounds,'rank_mapping':mapping,'max_concurrent_batches':v.max_concurrent_batches,'seq_per_dp':sc.max_num_seqs,'aggregate_seq':pc.data_parallel_size*sc.max_num_seqs,'budget':sc.max_num_batched_tokens,'context':v.model_config.max_model_len,'cache_dtype':v.cache_config.cache_dtype,'block_size':v.cache_config.block_size,'quantization':v.model_config.quantization,'moe_backend':v.kernel_config.moe_backend,'attention_backend':str(v.attention_config.backend),'speculation':{'method':sp.method,'K':sp.num_speculative_tokens,'draft_pp':sp.draft_parallel_config.pipeline_parallel_size,'draft_tp':sp.draft_parallel_config.tensor_parallel_size},'compilation':{'mode':str(v.compilation_config.cudagraph_mode),'max_capture_tokens':v.compilation_config.max_capture_size if hasattr(v.compilation_config,'max_capture_size') else None},'capacity':cap,'gpu_memory_utilization':v.cache_config.gpu_memory_utilization,'TMPDIR_socket_bytes':len(os.environ['TMPDIR'].encode())+37}
with (D/'cpu-config-validation-001.json').open('x') as f:json.dump(record,f,indent=2,default=str)
print(json.dumps(record,default=str),flush=True)
