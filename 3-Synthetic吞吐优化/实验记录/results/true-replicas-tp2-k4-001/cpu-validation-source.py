import torch,json,sys,hashlib
from pathlib import Path
from unittest.mock import patch
assert not torch.cuda.is_initialized()
def forbid(*a,**kw):raise RuntimeError('CUDA forbidden in CPU config validation')
torch.cuda._lazy_init=forbid
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
c=json.loads(Path(sys.argv[1]).read_text());a=make_arg_parser(FlexibleArgumentParser()).parse_args(c['argv'][3:]);a.model=a.model_tag;v=AsyncEngineArgs.from_cli_args(a).create_engine_config();p=v.parallel_config
assert (p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)==(2,1,1)
assert not p.enable_expert_parallel and not p.enable_dbo and not p.use_ubatching
assert v.scheduler_config.max_num_seqs==32 and v.scheduler_config.max_num_batched_tokens==8576
assert v.model_config.max_model_len==327680 and v.speculative_config.num_speculative_tokens==4
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
with patch('vllm.model_executor.layers.fused_moe.config.get_tensor_model_parallel_rank',return_value=0):
 m=FusedMoEParallelConfig.make(tp_size_=2,pcp_size_=1,dp_size_=1,sp_size_=1,vllm_parallel_config=p)
assert (m.tp_size,m.dp_size,m.ep_size,m.use_ep)==(2,1,1,False)
assert not torch.cuda.is_initialized()
print(json.dumps({'CPU_validated':True,'CUDA_initialized':False,'model_engine_created':False,'tp':2,'dp':1,'pp':1,'moe_tp':m.tp_size,'rank_accessor_mocked_for_CPU_only':True,'config_sha256':hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()}))
