from pathlib import Path
import json,sys,copy,hashlib
R=Path(__file__).resolve().parents[1];ID='k2-cohort-packet-001'
import torch
assert not torch.cuda.is_initialized()
def forbidden(*a,**kw):raise RuntimeError('CPUvalidation attemptedCUDA')
torch.cuda._lazy_init=forbidden
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser
c=json.loads((R/'configs'/(ID+'.json')).read_text())
args=make_arg_parser(FlexibleArgumentParser()).parse_args(c['argv'][3:]);args.model=args.model_tag
v=AsyncEngineArgs.from_cli_args(args).create_engine_config()
assert (v.parallel_config.tensor_parallel_size,v.parallel_config.data_parallel_size,v.parallel_config.pipeline_parallel_size)==(1,4,1)
assert v.parallel_config.enable_expert_parallel and v.parallel_config.enable_dbo
assert (v.scheduler_config.max_num_seqs,v.scheduler_config.max_num_batched_tokens)==(32,8576)
assert v.speculative_config.num_speculative_tokens==2 and not v.speculative_config.enable_adaptive_verification
hf=copy.deepcopy(v.model_config.hf_text_config.to_dict())
from c64_k2.profile import install_profile_bindings,verify_sources
state=install_profile_bindings()
assert state['speculative_tokens']==2 and state['target_query_bound']==3 and state['max_target_decode_rows']==96
from balanced_k4_20261115 import overlay,mixed_policy,ragged_policy,binding
assert overlay.eligible(v)
for k in (0,1,3,4,5):
 vv=copy.copy(v);vv.speculative_config=copy.copy(v.speculative_config);vv.speculative_config.num_speculative_tokens=k;assert not overlay.eligible(vv)
from c64_k2.scheduler import K2ContextScheduler
from c64_k2.extension import K2ContextWorkerExtension
source=K2ContextScheduler.schedule.__code__.co_filename
assert v.model_config.hf_text_config.to_dict()==hf
rows=0
for counts in [(0,0,0,0),(48,48,48,48),(96,96,96,96),(95,96,97,98),(4175,80,80,80),(4175,4175,4175,4175),(8576,8576,8576,8576)]:
 d=mixed_policy.decide(counts,enabled=True,num_ubatches=2,threshold=256)
 p=ragged_policy.plan(counts,2)
 if max(counts)<=96:assert not d.split and not p.enabled
 if p.enabled:assert all(sum(lane[r] for lane in p.lanes)==counts[r] for r in range(4))
 rows+=1
from balanced_k4_packet_20261115.policy import selected_rows
assert selected_rows()
verify_sources();assert not torch.cuda.is_initialized()
record={'CPU_passed':True,'CUDA_initialized':False,'profile':state,'edge_vectors':rows,'native_K':v.speculative_config.num_speculative_tokens,'scheduler_source':source,'HF_unchanged':True,'config_sha256':hashlib.sha256((R/'configs'/(ID+'.json')).read_bytes()).hexdigest()}
with (R/'results'/ID/'cpu-validation-001.json').open('x') as f:json.dump(record,f,indent=2)
print(json.dumps(record))
