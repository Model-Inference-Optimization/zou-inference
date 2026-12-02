from pathlib import Path
import os,sys,json,hashlib,copy
R=Path(__file__).resolve().parents[1];ID="short-context-8192-001";D=R/"results"/ID;c=json.loads((R/"configs"/(ID+".json")).read_text())
keep={k:os.environ[k] for k in ("HOME","USER","LOGNAME","LANG","LC_ALL","LC_CTYPE","TZ") if k in os.environ};keep.update(c["environment"]);keep["HF_HUB_OFFLINE"]="1";os.environ.clear();os.environ.update(keep);sys.path.insert(0,str(R/"runtime/patches"))
import torch
assert not torch.cuda.is_initialized()
def forbidden(*a,**kw):raise RuntimeError("CUDA forbidden during CPU validation")
torch.cuda._lazy_init=forbidden
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
args=make_arg_parser(FlexibleArgumentParser()).parse_args(c["argv"][3:]);args.model=args.model_tag
v=AsyncEngineArgs.from_cli_args(args).create_engine_config()
assert v.model_config.max_model_len==8192
assert (v.parallel_config.tensor_parallel_size,v.parallel_config.data_parallel_size,v.parallel_config.pipeline_parallel_size)==(1,4,1)
assert v.parallel_config.enable_expert_parallel and v.parallel_config.enable_dbo
assert (v.scheduler_config.max_num_seqs,v.scheduler_config.max_num_batched_tokens)==(32,8576)
hf_before=copy.deepcopy(v.model_config.hf_text_config.to_dict())
from c64_short_context.profile import install_profile_bindings,verify_sources
state=install_profile_bindings()
from balanced_k4_20261115 import overlay
assert overlay.eligible(v)
cases=0
for length in [8191,8193,132099,327680]:
 vv=copy.copy(v);vv.model_config=copy.copy(v.model_config);vv.model_config.max_model_len=length;assert not overlay.eligible(vv);cases+=1
assert v.model_config.hf_text_config.to_dict()==hf_before and 4100+1024+4<8192
from c64_short_context.scheduler import ShortContextScheduler
from c64_short_context.extension import ShortContextWorkerExtension
from balanced_k4_20261115.context_workspace import install_context_workspace
from types import SimpleNamespace
assert install_context_workspace(SimpleNamespace(vllm_config=v))=={"changed":False}
from vllm.models.deepseek_v4.nvidia import flashinfer_sparse
assert flashinfer_sparse._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE==128*1024**2
assert not flashinfer_sparse._flashinfer_dsv4_workspace_by_device and not torch.cuda.is_initialized()
verify_sources()
record={"CPU_validated":True,"CUDA_initialized":False,"model_created":False,"negative_context_cases":cases,"native_max_model_len":v.model_config.max_model_len,"hf_max_position_embeddings":hf_before["max_position_embeddings"],"hf_config_sha256":hashlib.sha256(json.dumps(hf_before,sort_keys=True).encode()).hexdigest(),"native_workspace_bytes":flashinfer_sparse._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE,"state":state,"config_sha256":hashlib.sha256((R/"configs"/(ID+".json")).read_bytes()).hexdigest()}
with (D/"cpu-validation-001.json").open("x") as f:json.dump(record,f,indent=2)
print(json.dumps(record),flush=True)
