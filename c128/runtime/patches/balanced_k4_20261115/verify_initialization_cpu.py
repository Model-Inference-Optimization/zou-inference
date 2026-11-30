"""Exercise real initializer and installation entry on CPU; no model or CUDA."""
from pathlib import Path
from types import SimpleNamespace as S,ModuleType
from collections import Counter
from dataclasses import dataclass
from unittest.mock import patch
import ast,json,os,sys,tempfile,contextlib,io
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from balanced_k4_20261115 import overlay,ragged_overlay
from balanced_k4_20261115.coordinator import BalancedCohortCoordinator
from balanced_k4_20261115.source import verify_sources
cfg=S(model_config=S(max_model_len=132099,hf_text_config=S(architectures=["DeepseekV4ForCausalLM"],index_head_dim=128,index_n_heads=64,index_topk=512)),
 parallel_config=S(tensor_parallel_size=1,data_parallel_size=4,pipeline_parallel_size=1,
 enable_expert_parallel=True,enable_dbo=True,all2all_backend="allgather_reducescatter",
 enable_eplb=False,enable_fault_tolerance=False,decode_context_parallel_size=1,
 prefill_context_parallel_size=1,dbo_decode_token_threshold=256,dbo_prefill_token_threshold=256,
 use_ubatching=True,num_ubatches=2,data_parallel_size_local=4,data_parallel_rank=0),
 speculative_config=S(method="dspark",num_speculative_tokens=4,enable_adaptive_verification=False,prefill_context_kv_only=False),
 attention_config=S(resolve_indexer_kv_dtype=lambda x:x),kernel_config=S(moe_backend="b12x"),
 scheduler_config=S(max_num_seqs=32,max_num_batched_tokens=8576),lora_config=None)
assert overlay.eligible(cfg)
called=[]
class AsyncBase:
 def __init__(self,config):
  self.vllm_config=config;self.max_num_scheduled_tokens=8576;self.max_num_active_reqs=32
tree=ast.parse((HERE/'base_scheduler.py').read_text())
cls=next(x for x in tree.body if isinstance(x,ast.ClassDef))
# The scheduling body has a separate native-source test; keep the real __init__ here.
cls.body=[x for x in cls.body if not isinstance(x,ast.Assign)]
ns=dict(AsyncScheduler=AsyncBase,eligible=overlay.eligible,Path=Path,os=os,
 SharedCoordinator=BalancedCohortCoordinator,install=lambda:called.append("core_hook"),
 Counter=Counter,json=json,sys=sys,verify_sources=verify_sources)
exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),str(HERE/'base_scheduler.py'),'exec'),ns)
base_env={k:v for k,v in os.environ.items() if not k.startswith(('TASK3_','TASK4_'))}
with tempfile.TemporaryDirectory(prefix='k4-init-',dir=HERE.parents[1]/'cache') as td:
 env={**base_env,'TASK3_PHASE_COORD':'1','TASK3_PHASE_RUN_DIR':td,'TASK3_PHASE_TIMEOUT_MS':'25','TASK3_PHASE_POLICY':'wall_cohort','TASK3_PHASE_MAX_WAIT_MS':'5000','TASK3_PHASE_MAX_DELAY_STEPS':'2'}
 with patch.dict(os.environ,env,clear=True),contextlib.redirect_stderr(io.StringIO()):
  obj=ns['WholePrefillScheduler'](cfg)
 assert called==["core_hook"] and obj._task3_phase_client.timeout_ns==25000000
 assert obj._task3_phase_client.policy=="wall_cohort"
 assert obj._task3_phase_client.max_wait_ns==5000000000
 obj._task3_phase_client.close()
 with patch.dict(os.environ,base_env,clear=True):
  try:ns['WholePrefillScheduler'](cfg);raise AssertionError("Must reject absent opt-in")
  except RuntimeError as e:assert "explicit opt-in" in str(e)
# Actual ragged install with inert module surfaces; same entry and source transformation.
dp=ModuleType('vllm.v1.worker.gpu.dp_utils')
@dataclass(frozen=True)
class Sync:pass
dp.DPSyncState=Sync
dp.sync_cudagraph_and_dp_padding=lambda *a,**k:None
ub=ModuleType('vllm.v1.worker.gpu.ubatch_utils')
class Runner:
 def prepare(self,*a,**k):return None
 def _make_forward_contexts(self,*a,**k):return None
ub.UBatchRunner=Runner
gpu=ModuleType('vllm.v1.worker.gpu');gpu.dp_utils=dp;gpu.ubatch_utils=ub
modules={'vllm.v1.worker.gpu':gpu,'vllm.v1.worker.gpu.dp_utils':dp,'vllm.v1.worker.gpu.ubatch_utils':ub}
old_prepare=Runner.prepare;old_sync=dp.sync_cudagraph_and_dp_padding
with patch.dict(sys.modules,modules),patch.dict(os.environ,{'TASK3_RAGGED_PIPELINE':'1'}):
 state=ragged_overlay.install(S(vllm_config=cfg))
assert state['enabled'] and Runner.prepare is not old_prepare
assert dp.sync_cudagraph_and_dp_padding is not old_sync
assert state['pure_decode_graph_preserved']
for f in HERE.glob('*.py'):
 if f.name==Path(__file__).name:continue
 assert 'TASK4_' not in f.read_text(),f
out={'passed':True,'actual_scheduler_initializer':True,'actual_ragged_install_entry':True,
 'coordinator_env_propagation':True,'missing_opt_in_rejected':True,'GPU_initialized':False}
(HERE/'initialization-cpu-evidence.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
