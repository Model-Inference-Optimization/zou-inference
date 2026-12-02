"""Exact argv/config roundtrip; fail if CUDA initialization is attempted."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,sys
P=Path(__file__).resolve().parent
import torch
assert not torch.cuda.is_initialized()
def forbidden(*a,**kw):raise AssertionError('CUDA forbidden during CLI config gate')
torch.cuda._lazy_init=forbidden;torch.cuda.init=forbidden
# Existing source-pinned config-only loader, no transport installation.
p=P.parent/'agrs_async_nightly/bootstrap.py'
spec=importlib.util.spec_from_file_location('adaptive_cli_config_loader',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
sys.meta_path.insert(0,module._Finder())
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.engine.arg_utils import AsyncEngineArgs
j=json.loads((P/'candidate-adaptive.json').read_text());argv=j['argv'][3:]
parser=make_arg_parser(FlexibleArgumentParser());args=parser.parse_args(argv)
if hasattr(args,'model_tag'):args.model=args.model_tag
engine_args=AsyncEngineArgs.from_cli_args(args)
v=engine_args.create_engine_config()
s=v.speculative_config;p=v.parallel_config
assert s.method=='dspark' and s.num_speculative_tokens==4 and s.enable_adaptive_verification
assert (p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)==(1,4,1) and p.enable_dbo and p.enable_expert_parallel
assert not torch.cuda.is_initialized()
r=dict(passed=True,actual_CLI_roundtrip=True,CUDA_initialized=False,CUDA_lazy_init_forbidden=True,
       method=s.method,K=s.num_speculative_tokens,adaptive=s.enable_adaptive_verification,
       graph=v.compilation_config.cudagraph_mode.name,graph_max_tokens=v.compilation_config.max_decode_cudagraph_capture_tokens,
       varlen_token_sizes=v.get_varlen_decode_cudagraph_token_sizes(5),config_sha256=hashlib.sha256((P/'candidate-adaptive.json').read_bytes()).hexdigest(),
       model_or_engine_created=False,scope='Config-only existing AgRs loader; no runtime patch install')
with (P/'cpu-cli-evidence-001.json').open('x') as f:json.dump(r,f,indent=2)
print(json.dumps(r,indent=2))
