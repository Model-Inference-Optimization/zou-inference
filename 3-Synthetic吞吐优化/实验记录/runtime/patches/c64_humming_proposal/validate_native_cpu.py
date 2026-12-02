"""Run with complete prepared configenvironment FROMPYTHONSTARTUP; rootonly.
Never initializesCUDA, models, distributedgroups, or workerextension.
"""
from pathlib import Path
import argparse,copy,hashlib,json,os,sys
p=argparse.ArgumentParser();p.add_argument('config',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
c=json.loads(a.config.read_text())
assert os.environ.get('TASK4_RUNTIME')=='0' and os.environ.get('SYN_HUMMING_STARTUP')=='1'
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3'
import torch
assert not torch.cuda.is_initialized()
def forbidden(*args,**kwargs):raise RuntimeError('CUDA forbidden during CPUparsergate')
torch.cuda._lazy_init=forbidden;torch.cuda.init=forbidden
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
args=make_arg_parser(FlexibleArgumentParser()).parse_args(c['argv'][3:]);args.model=args.model_tag
v=AsyncEngineArgs.from_cli_args(args).create_engine_config()
from c64_humming import overlay,integrity,source,mixed_overlay,ragged_overlay
from c64_humming.extension import validate_environment
validate_environment()
import vllm
pins=integrity.verify(Path(vllm.__file__).resolve().parent)
assert overlay.eligible(v) and v.kernel_config.moe_backend=='humming'
assert v.parallel_config.enable_dbo and v.parallel_config.num_ubatches==2
assert not v.speculative_config.enable_adaptive_verification
hf=copy.deepcopy(v.model_config.hf_text_config.to_dict())
assert hf['expert_dtype']=='fp4' and hf['swiglu_limit']==10.0 and hf['n_routed_experts']==256
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import _resolve_activation_key,_humming_input_schema
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.config import set_current_vllm_config
with set_current_vllm_config(v):
 assert _resolve_activation_key(None)==kMxfp8Dynamic
 schema=_humming_input_schema(None)
 assert schema is not None
# These imports must remain inert and backendtruthful. NoB12XEPmodule installed.
from c64_humming.scheduler import HummingCohortScheduler
from c64_humming.extension import HummingWorkerExtension
from vllm.v1.core.sched.scheduler import Scheduler
source.compile_schedule(Scheduler.schedule)
# q5per-request build/sparse metadata transformations compile only.
from vllm.v1.attention.backends.mla import indexer
from vllm.v1.worker.gpu import model_runner
core=overlay.load_core();root=Path(vllm.__file__).resolve().parent
b=overlay.compile_build(core,(root/overlay.INDEXER).read_text(),indexer.DeepseekV32IndexerMetadataBuilder.build,'cpu-varlen')
i=overlay.compile_inputs((root/overlay.RUNNER).read_text(),model_runner.GPUModelRunner.prepare_inputs,'cpu-inputs')
assert callable(b) and callable(i)
assert not any(x in sys.modules for x in ('task3_b12x_ep','task3_agrs_fp8_entry','task3_agrs_fp8_async_bridge'))
assert hf==v.model_config.hf_text_config.to_dict() and not torch.cuda.is_initialized()
r={'CPU_passed':True,'CUDA_initialized':False,'model_created':False,'native_parser':True,'backend':v.kernel_config.moe_backend,'humming_input_schema':str(schema),'original_HF_unchanged':True,'native_sources':pins,'config_sha256':hashlib.sha256(a.config.read_bytes()).hexdigest(),'GPU_qualified':False,'accuracy_qualified':False}
with a.output.open('x') as f:json.dump(r,f,indent=2)
print(json.dumps(r))
