from pathlib import Path
import json,torch
R=Path(__file__).resolve().parents[1];c=json.loads((R/'configs/dp4-moe-tp4-native-001.json').read_text())
assert not torch.cuda.is_initialized()
def forbidden(*a,**kw):raise RuntimeError('CPUgateCUDAforbidden')
torch.cuda._lazy_init=forbidden
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
a=make_arg_parser(FlexibleArgumentParser()).parse_args(c['argv'][3:]);a.model=a.model_tag;v=AsyncEngineArgs.from_cli_args(a).create_engine_config();p=v.parallel_config
assert (p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)==(1,4,1) and not p.enable_expert_parallel and not p.enable_dbo
from unittest.mock import patch
from types import SimpleNamespace
import vllm.model_executor.layers.fused_moe.config as fc
with patch.object(fc,'get_dp_group',return_value=SimpleNamespace(rank_in_group=0)):
 m=fc.FusedMoEParallelConfig.make(tp_size_=1,pcp_size_=1,dp_size_=4,sp_size_=1,vllm_parallel_config=p)
assert (m.tp_size,m.dp_size,m.ep_size,m.use_ep,m.use_all2all_kernels)==(4,4,1,False,False)
from vllm.model_executor.layers.fused_moe.b12x import B12xExperts
assert B12xExperts._supports_parallel_config(m) and not torch.cuda.is_initialized()
print(json.dumps({'passed':True,'CUDA_initialized':False,'nativeMoETP4DP4EPoff':True}))
