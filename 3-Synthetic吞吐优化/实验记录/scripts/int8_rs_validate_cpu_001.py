from pathlib import Path
import json,os
R=Path(__file__).resolve().parents[1];c=json.loads((R/'configs/int8-rs-decode-001.json').read_text())
import torch
assert not torch.cuda.is_initialized()
def forbidden(*a,**kw):raise RuntimeError('CUDA forbidden in CPUgate')
torch.cuda._lazy_init=forbidden
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
args=make_arg_parser(FlexibleArgumentParser()).parse_args(c['argv'][3:]);args.model=args.model_tag;v=AsyncEngineArgs.from_cli_args(args).create_engine_config();p=v.parallel_config;s=v.scheduler_config
assert (p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)==(1,4,1) and p.enable_expert_parallel and p.enable_dbo
assert s.max_num_seqs==32 and s.max_num_batched_tokens==8576 and v.speculative_config.num_speculative_tokens==4
from c64_int8_rs.runtime import eligible
for rows in [40,80,160]:assert eligible([rows]*4,4096,torch.bfloat16,torch)
for sizes in [[40,40,40,39],[0]*4,[20]*4,[320]*4]:assert not eligible(sizes,4096,torch.bfloat16,torch)
assert not torch.cuda.is_initialized()
print(json.dumps({'CPU_passed':True,'CUDA_initialized':False,'native_TP1DP4EP4':True,'original_K4budget8576seq32':True}))
