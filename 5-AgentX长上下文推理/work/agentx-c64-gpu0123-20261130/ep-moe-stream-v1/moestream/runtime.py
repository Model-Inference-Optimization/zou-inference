"""Eager DBO-only MoE lanes; native prepare/finalize and receiver waits intact."""
from __future__ import annotations
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path
from threading import get_ident
import inspect,json,os

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
SITE=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages')
RESULTS=Path('/home/zoujiarui/aiinfra/task4/results')
PINS={'vllm/model_executor/layers/fused_moe/modular_kernel.py':'0692f353e2ba6596c1d4abbad549b533e6838d0f8153b186686a9514c98b9b0a',
      'vllm/v1/worker/ubatching.py':'a5cecb63e1d5ea0f284f5f4e7023ce4ef8df4084b09c03ee7c3259878c464974',
      'vllm/v1/worker/workspace.py':'94f300f4999e7f1872f33cabeb22ccc1276323273d34b6771f0aa284c65c5233'}
_SCOPE=ContextVar('task4_moe_stream_scope',default=None)
_STATE=None


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def pin_receipt(path,want):
    path=Path(path);require(path.is_absolute()and not path.is_symlink()and path.resolve().is_relative_to(RESULTS)and digest(path)==want,'Exact actual four-rank admission receipt required')
    value=json.loads(path.read_text());require(value.get('passed')is True and value.get('returncode')==0 and value.get('formal_eligible')is False,'Passed actual operator controller receipt required')
    ranks=value.get('rank_summaries',[]);require(len(ranks)==4 and {x['rank']for x in ranks}==set(range(4)),'Four rank receipts required')
    overlap=0
    for item in ranks:
        p=Path(item['path']);require(digest(p)==item['sha256'],'Actual admission rank receipt changed')
        row=json.loads(p.read_text());require(row.get('passed')is True and row.get('status')=='operator_gate_complete','Completed admission allrank gate required')
        require(row['factory']['candidate_sha256']=='5354035802b78d8a9f79f88cd6577e3fa55dcd718b68f463d7548a39b0ab5a9d'and row['factory']['cap']==160,'Actual qualified frontend source differs')
        for label,grid in [('serial188',188),('overlap188',188),('overlap160',160)]:
            result=row['variants'][label];timeline=result['timeline']
            require(len(result['samples'])>=3 and all(s['output_byte_exact']and s['guards']for s in result['samples']),'Admission numeric samples failed')
            require(timeline['frontend_grid']==[1,1,grid]and timeline['materialized_phase_grids']==dict(fc1=[[1,1,376]],fc2=[[1,1,376]]),'Actual admission traced grids differ')
        overlap+=row['variants']['overlap160']['timeline']['actual_frontend_reduce_overlap_us']
    require(overlap>0,'Actual cap admission overlap absent')
    return dict(path=str(path),sha256=want,positive_actual_overlap_us=overlap)


def record_tree(value,stream,torch):
    if isinstance(value,torch.Tensor):
        if value.is_cuda:value.record_stream(stream)
    elif isinstance(value,(tuple,list)):
        for x in value:record_tree(x,stream,torch)
    elif isinstance(value,dict):
        for x in value.values():record_tree(x,stream,torch)


def current_context(ub):
    index=ub._THREAD_ID_TO_CONTEXT.get(get_ident())
    if index is None:return None
    ctx=ub._CURRENT_CONTEXTS[index]
    require(ctx is not None and ctx.id==index and index in(0,1),'Exact native two-ubatch current context')
    return ctx


def install(worker,admission_receipt,admission_sha256,*,parent_contract):
    """Parent installs corrected deterministic EP/async DBO first.

    parent_contract names/SHAs of *actual* already installed prepare/finalize
    and expert class source. No assumed legacy packet compatibility.
    """
    global _STATE
    require(_STATE is None and os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3','Fresh physical0123 MoE model overlay only')
    require(os.environ.get('TASK4_MOE_STREAMS')=='1','Explicit diagnostic optin required')
    manifest=ROOT/'manifest.json';require(digest(manifest)==os.environ.get('TASK4_MOE_STREAMS_SHA256'),'Exact own package optin')
    for rel,want in json.loads(manifest.read_text())['files'].items():require(digest(ROOT/rel)==want,'MoE overlay source drift '+rel)
    for rel,want in PINS.items():require(digest(SITE/rel)==want,'Actual native stream ABI drift '+rel)
    receipt=pin_receipt(admission_receipt,admission_sha256)
    import torch
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk
    from vllm.v1.worker import ubatching as ub,workspace
    from vllm.utils.torch_utils import current_stream
    p=worker.vllm_config.parallel_config;runner=worker.model_runner
    require((p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)==(1,4,1)and p.enable_expert_parallel and p.enable_dbo and not p.enable_eplb,'Corrected TP1DP4EP4 DBO only')
    require(getattr(runner,'model',None)is None and getattr(runner,'cudagraph_manager',None)is None,'Install before model/profile/graphs')
    require(ub._NUM_UBATCHES==2,'Exact two native ubatches only')
    require(isinstance(parent_contract,dict)and parent_contract.get('deterministic_native_ep')is True and parent_contract.get('receiver_waits_preserved')is True,'Corrected deterministic parent contract required')
    for role in('prepare_async','finalize_async'):
        item=parent_contract[role];path=Path(item['path']);require(digest(path)==item['sha256'],'Actual parent communication source drift')
        cls=__import__(item['module'],fromlist=[item['class']]);cls=getattr(cls,item['class']);func=getattr(cls,role)
        require(func.__module__==item['function_module']and Path(inspect.getsourcefile(func)).resolve()==path.resolve(),'Installed parent callback identity differs')
    original_apply=mk.FusedMoEKernelModularImpl.apply;original_experts=mk.FusedMoEKernelModularImpl._fused_experts
    for func in(original_apply,original_experts):require(Path(inspect.getsourcefile(func)).resolve()==(SITE/'vllm/model_executor/layers/fused_moe/modular_kernel.py').resolve(),'Exact native modular method required')
    from . import frontend
    frontend_state=frontend.install()
    streams=[torch.cuda.Stream()for _ in range(2)]
    ready=[torch.cuda.Event()for _ in range(2)];done=[torch.cuda.Event()for _ in range(2)];expert_done=[torch.cuda.Event()for _ in range(2)]
    state=dict(active=True,receipt=receipt,streams=streams,ready=ready,done=done,expert_done=expert_done,last_expert=None,
        calls=[0,0],expert_calls=[0,0],fallback_calls=0,failures=[],generation=os.environ['TASK4_LAUNCH_GENERATION'],rank=p.data_parallel_rank,parent_contract=parent_contract,formal_eligible=False)
    apply,experts=make_wrappers(original_apply,original_experts,torch,ub,current_stream,frontend,state,workspace.current_workspace_manager)
    mk.FusedMoEKernelModularImpl.apply=apply;mk.FusedMoEKernelModularImpl._fused_experts=experts
    _STATE=state
    return status()


def make_wrappers(original_apply,original_experts,torch,ub,current_stream,frontend,state,workspace_manager):
    streams=state['streams'];ready=state['ready'];done=state['done'];expert_done=state['expert_done']
    apply_signature=inspect.signature(original_apply)
    def apply(self,*args,**kwargs):
        ctx=current_context(ub)
        if ctx is None or torch.cuda.is_current_stream_capturing()or getattr(ctx.forward_context.cudagraph_runtime_mode,'name',None)!='NONE':
            state['fallback_calls']+=1;return original_apply(self,*args,**kwargs)
        # Graph replay bypasses Python; eager pure decode has <=384 global
        # lane rows under fixed maxseq32/K5/DP4. DP counts are existing CPU
        # metadata; never read device values or infer uneven rank shapes.
        dp=getattr(ctx.forward_context,'dp_metadata',None)
        require(dp is not None,'Exact existing CPU DP metadata required')
        counts=dp.get_chunk_sizes_across_dp_rank()
        require(isinstance(counts,list)and len(counts)==4 and all(type(x)is int and 0<=x<=8576 for x in counts),'Exact native host int4 DP counts required')
        global_rows=sum(counts)
        if global_rows<=512:state['fallback_calls']+=1;return original_apply(self,*args,**kwargs)
        require(global_rows<=34304,'Observed global MoE rows exceed gate capacity')
        lane=ctx.id;stream=streams[lane];main=current_stream()
        require(ctx.compute_stream==main and ctx.current_stream==main and _SCOPE.get()is None,'Native entry compute/current ownership required')
        require(self.prepare_finalize.supports_async()and self.prepare_finalize.supports_dbo(),'Actual async parent required')
        manager=workspace_manager()
        require(manager._num_ubatches==2,'Native workspace must own two isolated ubatch slots')
        require(getattr(self.fused_experts,'_epdiag',False)and getattr(self.fused_experts,'_lora_context',None)is None,'Deterministic EP/noLoRA provider required')
        inputs=(args,kwargs);record_tree(inputs,stream,torch);ready[lane].record(main);stream.wait_event(ready[lane])
        old_compute,old_current=ctx.compute_stream,ctx.current_stream
        ctx.compute_stream=stream;ctx.update_stream(stream)
        token=_SCOPE.set(dict(lane=lane,stream=stream,ctx=ctx,global_rows=global_rows))
        output=None
        try:
            output=original_apply(self,*args,**kwargs)
            require(isinstance(output,torch.Tensor),'Deferred/monolithic MoE output unsupported')
            record_tree(output,main,torch)
            bound=apply_signature.bind(self,*args,**kwargs);bound.apply_defaults()
            shared=bound.arguments.get('shared_experts')
            if shared is not None:
                require(getattr(shared,'enable_dbo',False)and isinstance(shared._output,list)and len(shared._output)==2,'Native per-ubatch shared-expert output required')
                record_tree(shared._output[lane],main,torch)
            state['calls'][lane]+=1
            return output
        except BaseException as error:
            state['failures'].append(type(error).__name__+': '+str(error));raise
        finally:
            # Own receiver has already joined own reduction before return.
            # Join only this lane at the dependent post-MoE boundary.
            done[lane].record(stream);main.wait_event(done[lane]);_SCOPE.reset(token)
            ctx.compute_stream=old_compute;ctx.current_stream=old_current;ctx.update_stream(main)
    def experts(self,*args,**kwargs):
        scope=_SCOPE.get()
        if scope is None:
            ctx=current_context(ub)
            if ctx is None or torch.cuda.is_current_stream_capturing()or getattr(ctx.forward_context.cudagraph_runtime_mode,'name',None)!='NONE':return original_experts(self,*args,**kwargs)
            # A mixed step may have one small lane. Keep its original stream
            # and kernel, but include it in the global expert-region chain.
            lane=ctx.id;stream=current_stream()
            require(ctx.compute_stream==stream,'Fallback experts current compute ownership')
        else:
            lane=scope['lane'];stream=scope['stream']
            require(current_stream()==stream and scope['ctx'].compute_stream==stream,'Experts must own its native DBO compute lane')
        if state['last_expert']is not None:stream.wait_event(expert_done[state['last_expert']])
        require(kwargs.get('expert_tokens_meta')is None,'AgRs native metadata-free expert path only')
        record_tree((args,kwargs),stream,torch)
        if scope is None:output=original_experts(self,*args,**kwargs)
        else:
            with frontend.capped():output=original_experts(self,*args,**kwargs)
        require(isinstance(output,torch.Tensor),'Deferred expert reduction unsupported')
        record_tree(output,stream,torch)
        # Includes native deterministic fixedsum, precedes _finalize/RS.
        expert_done[lane].record(stream);state['last_expert']=lane;state['expert_calls'][lane]+=1
        return output
    return apply,experts


def status():
    if _STATE is None:return dict(active=False)
    from . import frontend
    return {k:v for k,v in _STATE.items()if k not in('streams','ready','done','expert_done')}|dict(frontend=frontend.status())
