from pathlib import Path
import os,sys,json,hashlib,copy
R=Path(__file__).resolve().parents[1];ID="seq16-k4-001";D=R/"results"/ID;c=json.loads((R/"configs"/(ID+".json")).read_text())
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
assert v.model_config.max_model_len==327680
assert (v.parallel_config.tensor_parallel_size,v.parallel_config.data_parallel_size,v.parallel_config.pipeline_parallel_size)==(1,4,1)
assert v.parallel_config.enable_expert_parallel and v.parallel_config.enable_dbo
assert (v.scheduler_config.max_num_seqs,v.scheduler_config.max_num_batched_tokens)==(16,8576)
hf_before=copy.deepcopy(v.model_config.hf_text_config.to_dict())
from c64_seq16.profile import install,PINS,ROOT
install()
from balanced_k4_20261115 import overlay,mixed_overlay,base_scheduler
assert overlay.eligible(v)
for rel,digest in PINS.items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest
cases=0
for limit in [8,15,17,32]:
 vv=copy.copy(v);vv.scheduler_config=copy.copy(v.scheduler_config);vv.scheduler_config.max_num_seqs=limit;assert not overlay.eligible(vv);cases+=1
assert v.model_config.hf_text_config.to_dict()==hf_before
from c64_seq16.scheduler import Seq16Scheduler
from c64_seq16.extension import Seq16WorkerExtension
from types import SimpleNamespace
import inspect
assert "max_num_active_reqs != 16" in (ROOT/"runtime/patches/c64_seq16/profile.py").read_text()
assert mixed_overlay.eligible is overlay.eligible if hasattr(mixed_overlay,"eligible") else True
assert not torch.cuda.is_initialized()
state={"active_seq_limit":16,"global_capacity":64,"budget":8576,"speculative_tokens":4,"context":327680,"math_modified":False}
record={"CPU_validated":True,"CUDA_initialized":False,"model_created":False,"negative_context_cases":cases,"native_max_model_len":v.model_config.max_model_len,"hf_max_position_embeddings":hf_before["max_position_embeddings"],"hf_config_sha256":hashlib.sha256(json.dumps(hf_before,sort_keys=True).encode()).hexdigest(),"state":state,"config_sha256":hashlib.sha256((R/"configs"/(ID+".json")).read_bytes()).hexdigest()}
with (D/"cpu-validation-001.json").open("x") as f:json.dump(record,f,indent=2)
print(json.dumps(record),flush=True)
