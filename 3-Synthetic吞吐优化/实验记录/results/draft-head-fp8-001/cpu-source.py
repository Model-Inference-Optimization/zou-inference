import torch,json,sys
from pathlib import Path
assert not torch.cuda.is_initialized()
def forbidden(*a,**kw):raise RuntimeError('CUDA forbidden CPU check')
torch.cuda._lazy_init=forbidden
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
c=json.loads(Path(sys.argv[1]).read_text());a=make_arg_parser(FlexibleArgumentParser()).parse_args(c['argv'][3:]);a.model=a.model_tag;v=AsyncEngineArgs.from_cli_args(a).create_engine_config();s=v.speculative_config
assert s.draft_lm_head_quantization=='fp8' and s.draft_sample_method=='greedy' and s.num_speculative_tokens==4
assert s.rejection_sample_method not in ('synthetic','block','fly')
assert v.parallel_config.tensor_parallel_size==1 and v.parallel_config.data_parallel_size==4 and v.parallel_config.enable_expert_parallel
assert not torch.cuda.is_initialized()
print(json.dumps({'CPU_validated':True,'cuda_initialized':False,'native_draft_lm_head_quantization':s.draft_lm_head_quantization,'native_rejection_method':s.rejection_sample_method}))
