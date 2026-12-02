from pathlib import Path
import os,sys,json,hashlib,copy
R=Path(__file__).resolve().parents[1];ID="prefill-one-001";D=R/"results"/ID;c=json.loads((R/"configs"/(ID+".json")).read_text())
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
assert (v.scheduler_config.max_num_seqs,v.scheduler_config.max_num_batched_tokens)==(32,4288)
hf_before=copy.deepcopy(v.model_config.hf_text_config.to_dict())
from c64_prefill_one.profile import install_profile_bindings,install_scheduler_bindings,assert_bindings,verify_sources
state=install_profile_bindings()
from balanced_k4_20261115 import base_scheduler,overlay,policy
install_scheduler_bindings(base_scheduler);assert_bindings();assert overlay.eligible(v)
from c64_prefill_one.scheduler import PrefillBatchScheduler
from c64_prefill_one.extension import PrefillBatchWorkerExtension
from phase_coord_20261114.policy import Snapshot
for demand in [1,2,4,16,32]:
 assert policy.admission_quota([Snapshot(0,1,demand)]*4,0)==1
assert state["local_rows"]==4288 and state["global_rows"]==17152
assert state["cohort_capacity"]==1
cases=0
for budget in [2052,4287,4289,8576,17152]:
 vv=copy.copy(v);vv.scheduler_config=copy.copy(v.scheduler_config);vv.scheduler_config.max_num_batched_tokens=budget;assert not overlay.eligible(vv);cases+=1
assert v.model_config.hf_text_config.to_dict()==hf_before
assert not torch.cuda.is_initialized();verify_sources()
record={"CPU_validated":True,"CUDA_initialized":False,"model_created":False,"negative_context_cases":cases,"native_max_model_len":v.model_config.max_model_len,"hf_max_position_embeddings":hf_before["max_position_embeddings"],"hf_config_sha256":hashlib.sha256(json.dumps(hf_before,sort_keys=True).encode()).hexdigest(),"state":state,"config_sha256":hashlib.sha256((R/"configs"/(ID+".json")).read_bytes()).hexdigest()}
with (D/"cpu-validation-001.json").open("x") as f:json.dump(record,f,indent=2)
print(json.dumps(record),flush=True)
