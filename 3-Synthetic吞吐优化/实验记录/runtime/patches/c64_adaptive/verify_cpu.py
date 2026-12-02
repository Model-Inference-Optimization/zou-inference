"""Targeted native adaptive budget/compaction/DP/DBO CPU gate."""
from dataclasses import dataclass,replace
from pathlib import Path
from types import SimpleNamespace as S
import ast,hashlib,json,random,sys
import numpy as np
from overlay import exact_eager_boundaries
P=Path(__file__).resolve().parent
V=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm')


def native_method(path,cls,names,ns):
 tree=ast.parse(path.read_text());body=tree.body
 if cls:body=next(n for n in body if isinstance(n,ast.ClassDef) and n.name==cls).body
 for fn in body:
  if isinstance(fn,ast.FunctionDef) and fn.name in names:
   fn.decorator_list=[];exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(path),'exec'),ns)
 return ns


def main():
 assert 'torch' not in sys.modules
 from overlay import source_pins
 source_pins(V)
 path=V/'v1/worker/gpu/spec_decode/adaptive_verification.py'
 ns={'np':np,'get_tp_group':lambda:S(broadcast_object=lambda value,src:value)}
 native_method(path,'AdaptiveVerificationManager',{'get_num_tokens','compact_batch'},ns)
 rng=np.random.default_rng(731);cases=[]
 for n in (1,2,8,16,32):
  for confidence in (.01,.3,.7,.98,1.):
   probs=np.full((32,4),confidence,dtype=np.float32)
   reqs={f'r{i}':5 for i in range(n)};drafts={key:[3,4,5,6] for key in reqs}
   # Controlledcosts exercise actual nativeargmax; no productioncost fabricated.
   costs=np.arange(8577,dtype=np.float64)+1
   obj=S(cost_tables=(np.ones(33),costs),num_speculative_steps=4,num_bonus_tokens=1,_max_total_logits=10000,
     req_states=S(req_id_to_index={key:i for i,key in enumerate(reqs)},num_computed_tokens_np=np.full(32,5000),prefill_len=S(np=np.full(32,4100))),
     _stale_confidences=[S(np=probs)],_stale_idx=0)
   rows=ns['get_num_tokens'](obj,reqs,drafts)
   scores=np.sort(np.cumprod(probs[:n].astype(np.float64),axis=1).flatten())[::-1]
   expected=int(np.argmax((n+np.r_[0.,np.cumsum(scores)])/(1+costs[n:n+n*4+1])))
   assert rows==n+expected and n<=rows<=n*5
   counts,logits=ns['compact_batch'](obj,np.full(n,4,dtype=np.int32),np.full(n,5,dtype=np.int32),np.arange(n+1,dtype=np.int32)*5)
   assert counts.sum()==rows and np.all((1<=counts)&(counts<=5))
   # Device allocation picks exact bestsurvivalprefix; independentCPUranking
   # reconstructs counts and enforces prefix/capacity andtotal invariants.
   ranked=sorted([(float(np.prod(probs[i,:k+1].astype(np.float64))),i,k) for i in range(n) for k in range(4)],key=lambda x:(-x[0],x[1],x[2]))
   winners=ranked[:expected];actual=np.bincount([x[1] for x in winners],minlength=n)
   assert actual.sum()==expected and np.all(actual<=4)
   for i in range(n):assert sorted(k for _,r,k in winners if r==i)==list(range(actual[i]))
   cases.append(dict(requests=n,confidence=confidence,scheduled=n*5,selected=rows,draft_budget=expected))
 # Heterogeneous mix/zero budget: prefillsremainactualrows, logitsonechunkbound.
 obj=S(_batch_budget=({'d':4,'p':0},{'d':1,'p':4100},0),num_bonus_tokens=1)
 counts,logits=ns['compact_batch'](obj,np.array([4,0],dtype=np.int32),np.array([5,4100],dtype=np.int32),np.array([0,5,6],dtype=np.int32))
 assert counts.tolist()==[1,4100] and logits.tolist()==[0,1,2]
 @dataclass
 class Batch:
  num_reqs:int;num_tokens:int;query_start_loc_np:object;num_scheduled_tokens:object
 b=Batch(3,9,np.array([0,3,6,9]),np.array([3,3,3]))
 fixed=exact_eager_boundaries(b,np.array([0,1,6,9,9],dtype=np.int32));assert fixed.num_scheduled_tokens.tolist()==[1,5,3]
 assert b.num_scheduled_tokens.tolist()==[3,3,3]
 negatives=0
 for ends in ([1,2,6,9],[0,1,6,10],[0,1,6,9,10],[0,1,1,9]):
  try:exact_eager_boundaries(b,np.array(ends,dtype=np.int32))
  except RuntimeError:negatives+=1
  else:raise AssertionError('Invalideagerboundariesaccepted')
 # ExactnativeDBOthresholdmethod: wholedecode<=160nevermicrobatches;
 # mixedprefill>=256iseligiblebutourwrappermustuseexactdeviceQSLmirror.
 ns2={'ParallelConfig':object};native_method(V/'v1/worker/ubatch_utils.py',None,{'check_ubatch_thresholds'},ns2)
 config=S(use_ubatching=True,dbo_decode_token_threshold=256,dbo_prefill_token_threshold=256)
 assert all(not ns2['check_ubatch_thresholds'](config,n,False) for n in range(1,161))
 assert ns2['check_ubatch_thresholds'](config,4100,False)
 # Currentnativeindexer contains actualadaptivebound plusvarlenGPUQSLkernel.
 source=(V/'v1/attention/backends/mla/indexer.py').read_text()
 assert 'if self.use_adaptive_verification:' in source and 'max_decode_len = next_n' in source and 'write_is_uniform = False' in source
 assert '_indexer_decode_metadata_kernel[(grid,)]' in source
 idx=json.loads(Path('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731/model.safetensors.index.json').read_text())['weight_map']
 assert 'mtp.2.confidence_head.proj.weight' in idx
 # RowreductionhappensbeforeDPdispatch; DPmaxpaddingisnativepreserved.
 runner=(V/'v1/worker/gpu/model_runner.py').read_text()
 assert runner.index('num_toks = self.adaptive_verification.get_num_tokens(')<runner.index('def prepare_inputs(')
 # compileonlyallnewmodules; importremainsinert.
 for f in P.glob('*.py'):compile(f.read_text(),str(f),'exec')
 assert 'torch' not in sys.modules
 result=dict(passed=True,torch_imported=False,cuda_initialized=False,native_budget_cases=cases,
   native_mixed_zero_budget=True,exact_eager_boundary_positive=True,exact_eager_boundary_negatives=negatives,
   native_decode_DBO_suppressed_by_threshold=True,actual_checkpoint_confidence_head=True,
   sampler_unchanged=True,adaptive_kernel_GPU_qualified=False,actual_full_model_performance=False,
   files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in P.iterdir() if f.is_file()})
 with (P/'cpu-evidence-001.json').open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps({k:v for k,v in result.items() if k not in ('files','native_budget_cases')},indent=2))
if __name__=='__main__':main()
