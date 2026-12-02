from pathlib import Path
import os,sys,json,hashlib
R=Path(__file__).resolve().parents[1];ID='true-replicas-dp2ep2-k4-001';i=int(sys.argv[1]);c=json.loads((R/'configs'/(ID+f'-replica{i}.json')).read_text())
import torch
assert not torch.cuda.is_initialized()
def forbidden(*a,**kw):raise RuntimeError('CUDA forbidden in CPU parser gate')
torch.cuda._lazy_init=forbidden
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
args=make_arg_parser(FlexibleArgumentParser()).parse_args(c['argv'][3:]);args.model=args.model_tag;v=AsyncEngineArgs.from_cli_args(args).create_engine_config();p=v.parallel_config;s=v.scheduler_config
assert (p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)==(1,2,1) and p.enable_expert_parallel and not p.enable_dbo
assert s.max_num_seqs==32 and s.max_num_batched_tokens==8576 and s.async_scheduling
assert v.speculative_config.num_speculative_tokens==4 and v.speculative_config.method=='dspark'
from unittest.mock import patch
from types import SimpleNamespace
import vllm.model_executor.layers.fused_moe.config as fc
with patch.object(fc,'get_dp_group',return_value=SimpleNamespace(rank_in_group=0)):
 m=fc.FusedMoEParallelConfig.make(tp_size_=1,pcp_size_=1,dp_size_=2,sp_size_=1,vllm_parallel_config=p)
assert (m.tp_size,m.dp_size,m.ep_size,m.sp_size,m.use_ep,m.use_all2all_kernels)==(1,2,2,1,True,True)
from c64_dp2ep2_replicas.adapter import DPPairB12xEPExperts
assert DPPairB12xEPExperts._supports_parallel_config(m)
import c64_dp2ep2_replicas.extension as ext
import vllm.distributed as dist
import vllm.models.deepseek_v4.nvidia.flashinfer_sparse as native
mock=R/'results'/ID/f'replica{i}'/'cpu-hook-mock';(mock/'results'/ID/f'replica{i}').mkdir(parents=True)
ext.R=mock
with patch.object(dist,'get_tp_group',return_value=SimpleNamespace(rank_in_group=0)):
 ext.DP2EP2ReplicaExtension.init_worker_extension(SimpleNamespace(vllm_config=v))
assert native._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE>128*1024**2 and not torch.cuda.is_initialized()
row={'CPU_validated':True,'replica':i,'CUDA_initialized':False,'topology':{'tp':2,'dp':1,'pp':1,'MoE_tp':m.tp_size,'MoE_ep':m.ep_size,'SP':m.sp_size,'all2all_kernels':m.use_all2all_kernels},'workspace_bytes':native._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE,'no_model_constructed':True}
with (R/'results'/ID/f'replica{i}'/'cpu-validation-001.json').open('x') as f:json.dump(row,f,indent=2)
print(json.dumps(row))
