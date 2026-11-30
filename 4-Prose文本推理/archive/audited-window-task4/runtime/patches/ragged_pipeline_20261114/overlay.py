"""Use native DBO with real local rows and real per-lane EP message sizes."""
from __future__ import annotations
import ast,functools,hashlib,json,os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from .policy import plan

BASE=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm')
HERE=Path(__file__).resolve().parent
STATS=Counter()
_STATE=None

BRANCH="""
if bool(torch.all(allow_ubatching_across_dp == 1)):
    assert parallel_config is not None
    _task3_plan = _task3_ragged_plan(num_tokens_across_dp_full.tolist(),
                                   get_num_ubatches(parallel_config))
    if _task3_plan.enabled:
        return (
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_ubatches=len(_task3_plan.lanes),
            ),
            _task3_ragged_sync(
                num_tokens_across_dp=num_tokens_across_dp_full,
                uniform_token_count=None,
                max_query_len=None,
                eager=True,
                num_reqs=int(num_reqs_across_dp.max()),
                skip_drafts=skip_drafts,
                task3_lane_counts=_task3_plan.lanes,
            ),
        )
"""

def transformed_node():
    source=BASE/'v1/worker/gpu/dp_utils.py'
    pins=json.loads((HERE/'source-pins.json').read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest()!=pins['v1/worker/gpu/dp_utils.py']:
        raise RuntimeError('Rebase ragged pipeline against changed dp_utils')
    tree=ast.parse(source.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='sync_cudagraph_and_dp_padding')
    matches=[i for i,n in enumerate(node.body) if isinstance(n,ast.If)
             and 'allow_ubatching_across_dp' in ast.unparse(n.test)]
    if len(matches)!=1:raise RuntimeError('Unique native microbatch branch required')
    node.body[matches[0]:matches[0]+1]=ast.parse(BRANCH).body
    return node

def compiled_sync(namespace,sync_cls):
    namespace['_task3_ragged_plan']=lambda counts,n: _record_plan(counts,n)
    namespace['_task3_ragged_sync']=sync_cls
    node=transformed_node()
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
    local={}
    exec(compile(ast.fix_missing_locations(module),str(HERE/'ragged_native_dp.py'),'exec'),namespace,local)
    return local[node.name]

def _record_plan(counts,n):
    result=plan(counts,n)
    STATS[result.reason]+=1
    if result.enabled:
        STATS['real_rows']+=sum(result.counts)
        STATS['avoided_padding_rows']+=len(result.counts)*max(result.counts)-sum(result.counts)
    return result

def make_prepare(native):
    @functools.wraps(native)
    def prepare(self,input_batch,block_tables,slot_mappings,batch_desc,dp_sync_state=None,for_capture=False):
        counts=getattr(dp_sync_state,'task3_lane_counts',())
        if counts:
            if for_capture or batch_desc.cg_mode.name!='NONE':
                raise RuntimeError('Ragged batches must be eager, not captured')
            if input_batch.num_tokens_after_padding!=input_batch.num_tokens:
                raise RuntimeError('Ragged input unexpectedly padded')
            self._task3_ragged_lane_counts=counts
        try:
            return native(self,input_batch,block_tables,slot_mappings,batch_desc,dp_sync_state,for_capture)
        finally:
            self._task3_ragged_lane_counts=None
    return prepare

def make_contexts(native,namespace,rank_fn):
    @functools.wraps(native)
    def contexts(self,ubatch_slices,attn_metadata,slot_mappings_by_layer,is_padding):
        counts=getattr(self,'_task3_ragged_lane_counts',None)
        if counts is None:
            return native(self,ubatch_slices,attn_metadata,slot_mappings_by_layer,is_padding)
        torch=namespace['torch'];rank=rank_fn()
        if len(counts)!=len(ubatch_slices):raise RuntimeError('Lane count mismatch')
        result=[]
        for i,s in enumerate(ubatch_slices):
            if s.num_tokens!=counts[i][rank]:raise RuntimeError('Local slice disagrees with EP row count')
            dp=namespace['DPMetadata'].make(self.parallel_config,s.num_tokens,
                torch.tensor(counts[i],dtype=torch.int32,device='cpu'))
            result.append(namespace['create_forward_context'](
                attn_metadata[i],self.vllm_config,dp_metadata=dp,
                cudagraph_runtime_mode=namespace['CUDAGraphMode'].NONE,
                slot_mapping=slot_mappings_by_layer[i],is_padding=is_padding[i]))
        STATS['prepared_ragged_steps']+=1
        return result
    return contexts

def install(worker):
    global _STATE
    if _STATE is not None:return dict(_STATE)
    if os.environ.get('TASK3_RAGGED_PIPELINE')!='1':return {'enabled':False}
    from nonadaptive_varlen_20261114.overlay import eligible
    if not eligible(worker.vllm_config):raise RuntimeError('Expected qualified task3 native K3 runtime')
    p=worker.vllm_config.parallel_config
    if p.num_ubatches!=2 or p.enable_fault_tolerance:
        raise RuntimeError('Initial candidate uses the existing two-lane runner')
    from vllm.v1.worker.gpu import dp_utils,ubatch_utils
    @dataclass(frozen=True)
    class RaggedSync(dp_utils.DPSyncState):
        task3_lane_counts: tuple=()
    patched=compiled_sync(dp_utils.__dict__,RaggedSync)
    dp_utils.sync_cudagraph_and_dp_padding=patched
    runner=ubatch_utils.UBatchRunner
    runner.prepare=make_prepare(runner.prepare)
    runner._make_forward_contexts=make_contexts(runner._make_forward_contexts,
        ubatch_utils.__dict__,lambda:dp_utils.get_dp_group().rank_in_group)
    _STATE={'enabled':True,'real_per_lane_ep_counts':True,'inter_rank_padding':False,
            'additional_collectives':0,'pure_decode_graph_preserved':True,
            'gpu_qualified':False,'source_pins':json.loads((HERE/'source-pins.json').read_text())}
    return dict(_STATE)

def status():
    return {'installation':_STATE,'counters':dict(STATS)}
