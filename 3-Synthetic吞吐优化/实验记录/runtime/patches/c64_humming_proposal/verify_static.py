"""Local CPU source/policy review; never imports torch or vLLM."""
from pathlib import Path
from types import SimpleNamespace as NS
import ast,copy,hashlib,json,sys,types,concurrent.futures,tempfile
R=Path(__file__).resolve().parent;P=R/'c64_humming'
assert 'torch' not in sys.modules and 'vllm' not in sys.modules
sys.path.insert(0,str(R))
from c64_humming import overlay,varlen_core,bootstrap
extra=json.loads((R/'native-extra.json').read_text());snap=json.loads((R/'source-snapshot.json').read_text())
for p in R.rglob('*.py'):ast.parse(p.read_text())
for n,h in json.loads((P/'proposal-pins.json').read_text()).items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
config=NS(model_config=NS(hf_text_config=NS(architectures=['DeepseekV4ForCausalLM'],index_head_dim=128,index_n_heads=64,index_topk=512),max_model_len=327680),parallel_config=NS(tensor_parallel_size=1,data_parallel_size=4,pipeline_parallel_size=1,enable_expert_parallel=True,enable_dbo=True,all2all_backend='allgather_reducescatter',decode_context_parallel_size=1,prefill_context_parallel_size=1,dbo_decode_token_threshold=256,dbo_prefill_token_threshold=256),speculative_config=NS(method='dspark',num_speculative_tokens=4,enable_adaptive_verification=False,prefill_context_kv_only=False),attention_config=NS(resolve_indexer_kv_dtype=lambda x:'fp8'),kernel_config=NS(moe_backend='humming'),scheduler_config=NS(max_num_seqs=32,max_num_batched_tokens=8576),lora_config=None)
assert overlay.eligible(config)
neg=0
for target,field,value in [('kernel_config','moe_backend','b12x'),('parallel_config','enable_expert_parallel',False),('parallel_config','enable_dbo',False),('speculative_config','num_speculative_tokens',3),('model_config','max_model_len',8192),('scheduler_config','max_num_seqs',16)]:
 v=copy.deepcopy(config);setattr(getattr(v,target),field,value);assert not overlay.eligible(v);neg+=1
# Build exact native source transformations without executing those functions.
s=extra[overlay.INDEXER];assert s.count(overlay.BOUND_OLD)==1
ast.fix_missing_locations(varlen_core.patched_build_ast(s.replace(overlay.BOUND_OLD,overlay.BOUND_NEW,1)))
# Synthetic original function globals suffice: compile only, no invocation.
def original():pass
fn=overlay.compile_inputs(extra[overlay.RUNNER],original,'cpu-test');assert callable(fn)
configsource=snap['files'][snap['vllm_root']+'/config/vllm.py'];patched=bootstrap.patch(configsource);ast.parse(patched)
assert 'self.kernel_config.moe_backend == "humming"' in patched
assert patched.count(bootstrap.INSERT)==1
# Reproduce complete K4 native schedule transformation through local pinned text.
from c64_humming import phase_source,whole_source,slot_source,source,policy,phase_policy,mixed_policy,ragged_policy
native=extra['v1/core/sched/scheduler.py'];tree=ast.parse(native);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Scheduler');node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='schedule')
import textwrap
text=textwrap.dedent('\n'.join(native.splitlines()[node.lineno-1:node.end_lineno])+'\n')
assert text.count(phase_source.OLD)==1
phase_source.transformed=lambda:(text.replace(phase_source.OLD,phase_source.NEW,1),text)
out,orig=source.transformed();ast.parse(out)
assert 'request.is_prefill_chunk and 5 < num_new_tokens <= 4096' in out
assert 'self._task3_phase_defer if _task3_coordinated' in out
assert out.count('request.num_prompt_tokens - num_computed_tokens > 5')==2
vectors=0
for a in [0,1,2,16,32,64,96,160,4175,8576]:
 for b in [0,1,32,160,4175,8576]:
  counts=(a,b,b,a)
  d=mixed_policy.decide(counts,enabled=True,num_ubatches=2,threshold=256)
  p=ragged_policy.plan(counts,2)
  if p.enabled:assert all(sum(l[r] for l in p.lanes)==counts[r] for r in range(4))
  if max(counts)<=160:assert not d.split and not p.enabled
  vectors+=1
from c64_humming.coordinator import ExtendedCohortCoordinator
import os
os.environ['SYN_COHORT_MAX_WAIT_MS']='30000'
# Four threaded peers (flock protocol). This is CPU coordination only.
with tempfile.TemporaryDirectory() as d:
 peers=[ExtendedCohortCoordinator(d,i,policy='wall_cohort',timeout_ms=100) for i in range(4)]
 for step,states in enumerate([[phase_policy.Snapshot(0,16,2)]*4,[phase_policy.Snapshot(0,16,0)]*4,[phase_policy.Snapshot(1,16,0)]*4]):
  with concurrent.futures.ThreadPoolExecutor(4) as pool:ds=list(pool.map(lambda x:x[0].exchange(0,step,x[1]),zip(peers,states)))
  assert len({(x.allow,x.reason) for x in ds})==1
  assert all(x.coordinated for x in ds)
 for p in peers:p.close()
assert 'torch' not in sys.modules and 'vllm' not in sys.modules
r={'static_passed':True,'torch_imported':False,'CUDA_initialized':False,'native_functions_only_compiled_not_executed':True,'negative_eligibility':neg,'ragged_vectors':vectors,'coordinator_thread_epochs':3,'GPU_tested':False,'native_parser_tested':False,'numerical_qualified':False,'end_to_end_score':None}
(R/'static-check.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
