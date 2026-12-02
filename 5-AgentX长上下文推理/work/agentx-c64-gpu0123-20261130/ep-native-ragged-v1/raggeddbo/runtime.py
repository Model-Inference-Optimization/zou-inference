"""Pinned ragged consensus composed outside V5's existing aligned staging."""
from __future__ import annotations
import ast,functools,inspect,json,os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from .policy import plan
from .contracts import PACKAGE,SITE,PINS,sha,require
_STATE=None
STATS=Counter()
_LAST=None
BRANCH='''
if bool(torch.all(allow_ubatching_across_dp == 1)):
    assert parallel_config is not None
    _task4_plan = _task4_ragged_plan(num_tokens_across_dp_full.tolist(),
                                   get_num_ubatches(parallel_config))
    if _task4_plan.enabled:
        return (
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_ubatches=len(_task4_plan.lanes),
            ),
            _task4_ragged_sync(
                num_tokens_across_dp=num_tokens_across_dp_full,
                uniform_token_count=None,
                max_query_len=None,
                eager=True,
                num_reqs=int(num_reqs_across_dp.max()),
                skip_drafts=skip_drafts,
                task4_lane_counts=_task4_plan.lanes,
            ),
        )
'''

def transformed_node(source):
 tree=ast.parse(source);nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='sync_cudagraph_and_dp_padding']
 require(len(nodes)==1,'Exact native DP sync definition');node=nodes[0]
 matches=[i for i,n in enumerate(node.body)if isinstance(n,ast.If)and ast.unparse(n.test)=='torch.all(allow_ubatching_across_dp == 1)']
 require(len(matches)==1,'Exact one native split branch');node.body[matches[0]:matches[0]+1]=ast.parse(BRANCH).body
 return node

def compiled_sync(namespace,sync_cls,source):
 namespace['_task4_ragged_plan']=record_plan;namespace['_task4_ragged_sync']=sync_cls
 node=transformed_node(source);future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0);out={}
 exec(compile(ast.fix_missing_locations(ast.Module(body=[future,node],type_ignores=[])),str(PACKAGE/'raggeddbo/ragged_native_dp.py'),'exec'),namespace,out)
 return out[node.name]

def record_plan(counts,n):
 global _LAST
 p=plan(counts,n);STATS[p.reason]+=1
 if p.enabled:
  STATS['real_rows']+=sum(p.counts);STATS['avoided_padding_rows']+=4*max(p.counts)-sum(p.counts)
  _LAST=dict(counts=p.counts,lanes=p.lanes)
 return p

def make_prepare(native):
 @functools.wraps(native)
 def prepare(self,input_batch,block_tables,slot_mappings,batch_desc,dp_sync_state=None,for_capture=False):
  counts=getattr(dp_sync_state,'task4_lane_counts',())
  require(getattr(self,'_task4_ragged_lane_counts',None)is None,'No reentrant prepare state')
  if counts:
   require(not for_capture and batch_desc.cg_mode.name=='NONE'and batch_desc.num_ubatches==2,'Ragged eager two-lane descriptor only')
   require(input_batch.num_tokens_after_padding==input_batch.num_tokens,'Ragged has no interrank padding')
   require(len(counts)==2 and all(len(v)==4 and all(type(x)is int and x>0 for x in v)for v in counts),'Real positive allrank lane counts')
   self._task4_ragged_lane_counts=counts
  try:return native(self,input_batch,block_tables,slot_mappings,batch_desc,dp_sync_state,for_capture)
  finally:self._task4_ragged_lane_counts=None
 return prepare

def make_contexts(native,namespace,rank_fn):
 @functools.wraps(native)
 def contexts(self,ubatch_slices,attn_metadata,slot_mappings_by_layer,is_padding):
  counts=getattr(self,'_task4_ragged_lane_counts',None)
  if counts is None:return native(self,ubatch_slices,attn_metadata,slot_mappings_by_layer,is_padding)
  rank=rank_fn();require(len(counts)==len(ubatch_slices)==2,'Two real ragged lanes')
  result=[]
  for i,s in enumerate(ubatch_slices):
   require(s.num_tokens==counts[i][rank],'Local slice must match actual EP lane rows')
   dp=namespace['DPMetadata'].make(self.parallel_config,s.num_tokens,namespace['torch'].tensor(counts[i],dtype=namespace['torch'].int32,device='cpu'))
   result.append(namespace['create_forward_context'](attn_metadata[i],self.vllm_config,dp_metadata=dp,
       cudagraph_runtime_mode=namespace['CUDAGraphMode'].NONE,slot_mapping=slot_mappings_by_layer[i],is_padding=is_padding[i]))
  STATS['prepared_ragged_steps']+=1
  return result
 return contexts

def install(worker):
 global _STATE
 require(_STATE is None and os.environ.get('TASK4_NATIVE_RAGGED')=='1'and os.environ.get('VLLM_DBO_COMM_SMS')=='0','Fresh explicit ragged child only')
 from vllm.v1.worker.gpu import dp_utils,ubatch_utils
 from nativedbo import aligned
 p=worker.vllm_config.parallel_config;r=worker.model_runner
 require(p.num_ubatches==2 and p.enable_dbo and p.enable_expert_parallel and not p.enable_fault_tolerance,'Native two-lane EP4 only')
 require(getattr(r,'model',None)is None and getattr(r,'cudagraph_manager',None)is None,'Install before model/profile/graphs')
 for rel,want in PINS.items():require(sha(SITE/rel)==want,'Native ABI pin '+rel)
 cls=ubatch_utils.UBatchRunner;sync=dp_utils.sync_cudagraph_and_dp_padding
 require(sync.__globals__ is vars(dp_utils)and Path(sync.__code__.co_filename).resolve()==SITE/'v1/worker/gpu/dp_utils.py','No other DP sync wrapper')
 require(dp_utils.dispatch_cg_and_sync_dp.__globals__ is vars(dp_utils),'Native dispatcher same globals')
 require(aligned._INSTALLED,'Parent aligned staging must precede ragged wrapper')
 expected=Path(aligned.__file__).with_name('<nightly_aligned_dbo_methods>').resolve()
 require(Path(cls.prepare.__code__.co_filename).resolve()==expected and cls.prepare.__globals__.get('_task3_dbo_begin_prepare')is aligned.begin_prepare,'Exact already aligned prepare; do not double patch')
 require(Path(cls.begin_capturable_run.__code__.co_filename).resolve()==expected and cls.begin_capturable_run.__globals__.get('_task3_dbo_slice_model_inputs')is aligned.slice_aligned_model_inputs,'Exact aligned launch preserved')
 original_contexts=cls._make_forward_contexts;require(Path(original_contexts.__code__.co_filename).resolve()==SITE/'v1/worker/gpu/ubatch_utils.py','Exact native forward-context builder')
 @dataclass(frozen=True)
 class RaggedSync(dp_utils.DPSyncState):
  task4_lane_counts:tuple=()
 patched=compiled_sync(vars(dp_utils),RaggedSync,(SITE/'v1/worker/gpu/dp_utils.py').read_text())
 prepared=make_prepare(cls.prepare);contexts=make_contexts(original_contexts,vars(ubatch_utils),lambda:dp_utils.get_dp_group().rank_in_group)
 dp_utils.sync_cudagraph_and_dp_padding=patched;cls.prepare=prepared;cls._make_forward_contexts=contexts
 _STATE=dict(active=True,rank=p.data_parallel_rank,generation=os.environ['TASK4_LAUNCH_GENERATION'],real_per_lane_ep_counts=True,inter_rank_padding=False,additional_collectives=0,pure_decode_max_rows=192,pure_decode_graph_preserved=True,
    zero_single_rank_native_fallback=True,aligned_prepare_retained=True,aligned_launch_retained=True,attention_native_FIFO=True,formal_eligible=False)
 return status()

def status():return dict(active=False)if _STATE is None else dict(_STATE,counters=dict(STATS),last_plan=_LAST)
