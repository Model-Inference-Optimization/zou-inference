from pathlib import Path
import sys,os,json,hashlib
R=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127');ID='true-replicas-pp2-k4-001';index=int(sys.argv[1]);D=R/'results'/ID/f'replica{index}';path=R/'configs'/(ID+f'-replica{index}.json');c=json.loads(path.read_text())
keep={k:os.environ[k] for k in ('HOME','USER','LOGNAME','LANG','LC_ALL','LC_CTYPE','TZ') if k in os.environ};keep.update(c['environment']);keep['HF_HUB_OFFLINE']='1';os.environ.clear();os.environ.update(keep);sys.path.insert(0,str(R/'runtime/patches'))
import torch
assert not torch.cuda.is_initialized()
def forbidden(*a,**kw):raise RuntimeError('CUDA forbidden in CPU true-replica validation')
torch.cuda._lazy_init=forbidden
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
args=make_arg_parser(FlexibleArgumentParser()).parse_args(c['argv'][3:]);args.model=args.model_tag;v=AsyncEngineArgs.from_cli_args(args).create_engine_config();pc=v.parallel_config;sc=v.scheduler_config
assert (pc.pipeline_parallel_size,pc.data_parallel_size,pc.tensor_parallel_size)==(2,1,1)
assert pc.world_size_across_dp==pc.world_size==2 and not pc.enable_expert_parallel and not pc.enable_dbo and not pc.use_ubatching
assert sc.max_num_seqs==32 and sc.max_num_batched_tokens==8576 and sc.async_scheduling and v.max_concurrent_batches==3
assert v.model_config.max_model_len==327680 and v.cache_config.block_size==256 and v.cache_config.gpu_memory_utilization==0.96
assert v.speculative_config.method=='dspark' and v.speculative_config.num_speculative_tokens==4
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
moe=FusedMoEParallelConfig.make(tp_size_=1,pcp_size_=1,dp_size_=1,sp_size_=1,vllm_parallel_config=pc)
assert (moe.tp_size,moe.dp_size,moe.ep_size,moe.use_ep)==(1,1,1,False)
from vllm.distributed.utils import get_pp_indices
assert [get_pp_indices(43,x,2) for x in range(2)]==[(0,23),(23,43)]
import c64_true_replicas.metadata as module
from types import SimpleNamespace
from unittest.mock import patch
import vllm.distributed as distributed
import vllm.models.deepseek_v4.nvidia.flashinfer_sparse as native
mock=D/'cpu-hook-mock';(mock/'results'/ID/f'replica{index}').mkdir(parents=True);module.ROOT=mock
with patch.object(distributed,'get_pp_group',return_value=SimpleNamespace(rank_in_group=0)):
 module.TrueReplicaPP2Extension.init_worker_extension(SimpleNamespace(vllm_config=v))
assert native._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE==432*1024**2 and not native._flashinfer_dsv4_workspace_by_device
assert not torch.cuda.is_initialized()
record={'CPU_validated':True,'CUDA_initialized':False,'engine_model_created':False,'config_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'replica':index,'physical_GPUs':c['gpu_ids'],'native_topology':{'pp':2,'dp':1,'tp':1,'ep_enabled':False,'effective_MoE_tp':moe.tp_size,'effective_MoE_dp':moe.dp_size,'effective_MoE_ep':moe.ep_size},'native_PP_bounds':[[0,23],[23,43]],'actual_capacity_hook_bytes':native._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE,'seq32':sc.max_num_seqs,'budget':sc.max_num_batched_tokens,'TMPDIR_socket_bound_bytes':len(os.environ['TMPDIR'].encode())+37,'no_cross_replica_groups':True,'weights_fit_GPU_measured':False,'memory_fit_evidence':'rawheaders77.646/78.758GiB plusactualPP4smallretainedoverhead predicts~78.4/79.4GiB;~91.17GiBbudget at0.96;startupmustmeasureKV>=6GiB'}
with (D/'cpu-validation-001.json').open('x') as f:json.dump(record,f,indent=2)
print(json.dumps(record),flush=True)
