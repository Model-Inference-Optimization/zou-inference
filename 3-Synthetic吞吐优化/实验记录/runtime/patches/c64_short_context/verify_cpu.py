"""Native argv/config gate only. No engine/model, no CUDA initialization."""
from pathlib import Path
from types import SimpleNamespace as S
import copy,hashlib,importlib.util,json,os,sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ID='short-context-k4-001'
path=ROOT/'configs'/(ID+'.json')
c=json.loads(path.read_text())
# sitecustomize runtime installation is intentionally absent in this CPU probe.
keep={k:os.environ[k] for k in ('HOME','USER','LOGNAME','LANG','LC_ALL','LC_CTYPE','TZ') if k in os.environ}
keep.update(c['environment']);keep['TASK4_RUNTIME']='0';keep['HF_HUB_OFFLINE']='1';keep['PYTHONDONTWRITEBYTECODE']='1'
os.environ.clear();os.environ.update(keep)
sys.path.insert(0,str(HERE.parent))
import torch
assert not torch.cuda.is_initialized()
def forbidden(*args,**kwargs):raise RuntimeError('CUDA initialization forbidden in CPU short-context gate')
torch.cuda._lazy_init=forbidden;torch.cuda.init=forbidden
# Same exact pinned config compatibility loader as selected baseline, without
# installing transport/operator runtime or constructing an engine.
p=HERE.parent/'agrs_async_nightly/bootstrap.py'
spec=importlib.util.spec_from_file_location('_short_context_config_bootstrap',p)
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b);sys.meta_path.insert(0,b._Finder())
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
args=make_arg_parser(FlexibleArgumentParser()).parse_args(c['argv'][3:]);args.model=args.model_tag
v=AsyncEngineArgs.from_cli_args(args).create_engine_config()
from c64_short_context import profile
from balanced_k4_20261115 import overlay
m,p,s,sch=v.model_config,v.parallel_config,v.speculative_config,v.scheduler_config
assert not overlay.eligible(v)
hf_before=copy.deepcopy(m.hf_config.to_dict())
state=profile.install_profile_bindings();assert profile.install_profile_bindings() is state
assert overlay.eligible(v)
assert m.max_model_len==8192 and (p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)==(1,4,1)
assert p.enable_expert_parallel and p.enable_dbo and p.all2all_backend=='allgather_reducescatter'
assert (s.method,s.num_speculative_tokens)==('dspark',4) and not s.enable_adaptive_verification
assert (sch.max_num_seqs,sch.max_num_batched_tokens)==(32,8576) and sch.async_scheduling
assert v.cache_config.block_size==256 and v.cache_config.cache_dtype=='fp8'
assert c['gpu_ids']==[0,1,2,3] and os.environ['CUDA_VISIBLE_DEVICES']=='0,1,2,3'
assert hf_before==m.hf_config.to_dict()
rejections=[]
for group,key,bad in [
 ('model_config','max_model_len',8191),('model_config','max_model_len',5120),
 ('model_config','max_model_len',132099),('model_config','max_model_len',327680),
 ('parallel_config','tensor_parallel_size',2),('parallel_config','data_parallel_size',2),
 ('parallel_config','enable_expert_parallel',False),('parallel_config','enable_dbo',False),
 ('speculative_config','num_speculative_tokens',5),('speculative_config','enable_adaptive_verification',True),
 ('scheduler_config','max_num_seqs',64),('scheduler_config','max_num_batched_tokens',8192),
 ('kernel_config','moe_backend','cutlass')]:
 obj=getattr(v,group);old=getattr(obj,key);setattr(obj,key,bad)
 assert not overlay.eligible(v),(group,key,bad)
 setattr(obj,key,old);rejections.append([group,key,bad])
# Import actual scheduler wrapper; confirm no stale imported-by-value guard.
from c64_short_context.scheduler import ShortContextScheduler
from cohort_window.scheduler import ExtendedCohortScheduler
from balanced_k4_20261115 import base_scheduler
assert ShortContextScheduler is ExtendedCohortScheduler and base_scheduler.eligible is overlay.eligible
assert sch.get_scheduler_cls() is ExtendedCohortScheduler
profile.assert_bindings()
# Native workspace hook executes with genuine8192 config and returns unchanged128MiB.
from balanced_k4_20261115.context_workspace import install_context_workspace
from vllm.models.deepseek_v4.nvidia import flashinfer_sparse
workspace=install_context_workspace(S(vllm_config=v))
assert workspace=={'changed':False} and flashinfer_sparse._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE==128*1024**2
assert not flashinfer_sparse._flashinfer_dsv4_workspace_by_device
# Derived native allocator metadata capacities; these are pure integer formulas.
maximum=4100+1024+s.num_speculative_tokens
assert maximum<8192
c128width=((8192+127)//128+127)//128*128
oldwidth=((327680+127)//128+127)//128*128
assert c128width==128 and oldwidth==2560 and (maximum+127)//128<=c128width
native_root=Path(__import__('vllm').__file__).resolve().parent
source_paths=['models/deepseek_v4/sparse_mla.py','models/deepseek_v4/common/ops/cache_utils.py','models/deepseek_v4/attention.py','models/deepseek_v4/compressor.py','v1/attention/backends/mla/indexer.py','v1/core/kv_cache_utils.py','v1/kv_cache_interface.py']
source_hashes={name:hashlib.sha256((native_root/name).read_bytes()).hexdigest() for name in source_paths}
assert not torch.cuda.is_initialized()
record=dict(passed=True,actual_native_CLI_roundtrip=True,CUDA_initialized=False,CUDA_lazy_init_forbidden=True,engine_created=False,model_loaded=False,
 config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),profile=state,native_sources=source_hashes,
 exact_scope_rejections=rejections,HF_config_unchanged=True,context=8192,max_actual_plus_drafts=maximum,
 topology={'tp':p.tensor_parallel_size,'dp':p.data_parallel_size,'EP':p.enable_expert_parallel,'DBO':p.enable_dbo},
 K=s.num_speculative_tokens,seq_per_DP=sch.max_num_seqs,budget=sch.max_num_batched_tokens,
 scheduler_class_identity_preserved=True,scheduler_eligible_alias_verified=True,
 capacities={'C128A_columns':c128width,'previous_C128A_columns':oldwidth,'block_table_columns':8192//256,'previous_block_table_columns':327680//256,'FlashInfer_workspace_bytes':flashinfer_sparse._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE},
 no_model_math_changes=True,GPU_qualified=False)
output=ROOT/'results'/ID/'cpu-validation-001.json'
with output.open('x') as f:json.dump(record,f,indent=2,default=str)
print(json.dumps(record,default=str),flush=True)
