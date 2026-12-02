"""Fixed preallocated status/scratch; selector original once, no hot host sync."""
from functools import wraps
import importlib.util
import inspect
import json
import os
from pathlib import Path
from contracts import PACKAGE,PRIMITIVE,PINS,KERNEL_SHA,digest,require,verify_sources,receipt

_STATE=None
MAX_ROWS=8576
GUARD=1024
STREAM_SLOTS=8


def install(worker):
    global _STATE
    require(_STATE is None and os.environ.get('TASK4_STABLE_CUTOFF')=='1','Fresh explicit stable selector diagnostic')
    verify_sources()
    require(digest(PACKAGE/'manifest.json')==os.environ.get('TASK4_STABLE_CUTOFF_PACKAGE_SHA256'),'Exact model adapter optin')
    for n,h in json.loads((PACKAGE/'manifest.json').read_text())['files'].items():require(digest(PACKAGE/n)==h,'Adapter source drift '+n)
    gate=receipt(os.environ['TASK4_STABLE_CUTOFF_GATE'],os.environ['TASK4_STABLE_CUTOFF_GATE_SHA256'])
    p=worker.vllm_config.parallel_config;c=worker.vllm_config
    require(c.scheduler_config.max_num_batched_tokens==MAX_ROWS and not p.enable_dbo and p.tensor_parallel_size==1 and p.data_parallel_size==4 and p.enable_expert_parallel,'Exact EPdet noDBO8576 profile')
    require(c.speculative_config.num_speculative_tokens==5 and c.speculative_config.method=='dspark','Original K5')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3','Only physical0123')
    from vllm import _custom_ops as ops
    canonical=ops.top_k_per_row_prefill
    require(getattr(canonical,'_task4_canonical_topk',False)and getattr(canonical,'__wrapped__',None)is not None,'Exact canonical parent wrapper required')
    cells=dict(zip(canonical.__code__.co_freevars,[x.cell_contents for x in canonical.__closure__]))
    require(set(cells)=={'original','sorter'}and cells['original']is canonical.__wrapped__,'Exact native once canonical closure')
    native=cells['original']
    require(Path(inspect.getsourcefile(native)).resolve()==Path(ops.__file__).resolve(),'Original unwrapped native selector required')
    spec=importlib.util.spec_from_file_location('_passed_stable_cutoff_v2',PRIMITIVE/'kernel.py');kernel=importlib.util.module_from_spec(spec);spec.loader.exec_module(kernel)
    import torch
    from vllm.triton_utils import triton
    from .status_kernel import aggregate
    runner=worker.model_runner
    require(getattr(runner,'model',None)is None and getattr(runner,'cudagraph_manager',None)is None,'Allocate before model/profile/graph only')
    data=torch.full((STREAM_SLOTS,MAX_ROWS*4+2*GUARD),-17171,dtype=torch.int32,device=runner.device)
    scratch=data[:,GUARD:GUARD+MAX_ROWS*4].view(STREAM_SLOTS,MAX_ROWS,4)
    sticky=torch.zeros((STREAM_SLOTS,4),dtype=torch.int64,device=runner.device)
    streams={}
    failures=[]
    @wraps(native)
    def call(logits,starts,ends,output,rows,stride0,stride1,topk):
        try:
            require(topk==512 and rows==logits.shape[0]and 0<=rows<=MAX_ROWS,'Bounded actual native rowcount/topk')
            require(logits.dtype==torch.float32 and logits.ndim==2 and 1<=logits.shape[1]<=65536 and stride0==logits.stride(0)and stride1==logits.stride(1)==1,'Bounded actual FP32 logits width/stride')
            require(output.dtype==torch.int32 and output.shape==(rows,512)and output.is_contiguous(),'Native destination contiguous512 before original selector')
            require(starts.dtype==torch.int32 and ends.dtype==torch.int32 and starts.shape==(rows,)and ends.shape==(rows,),'Exact actual starts/ends before original selector')
            require(all(t.device==logits.device for t in(output,starts,ends)),'Original selector same-device ABI')
            stream=int(torch.cuda.current_stream(logits.device).cuda_stream)
            if stream not in streams:
                require(len(streams)<STREAM_SLOTS,'At most8 preallocated private scoring streams')
                streams[stream]=len(streams)
            slot=streams[stream]
            result=native(logits,starts,ends,output,rows,stride0,stride1,topk)
            kernel.repair(logits,starts,ends,output,scratch[slot,:rows])
            if rows:aggregate[(1,)](scratch[slot],sticky[slot],rows,triton.next_power_of_2(rows),num_warps=8)
            return result
        except BaseException as error:
            failures.append(type(error).__name__+': '+str(error));raise
    call._task4_stable_cutoff=True
    ops.top_k_per_row_prefill=call
    _STATE=dict(active=True,generation=os.environ['TASK4_LAUNCH_GENERATION'],rank=p.data_parallel_rank,
                native=native,wrapper=call,data=data,scratch=scratch,sticky=sticky,failures=failures,
                gate=gate,streams=streams,kernel_sha256=KERNEL_SHA,runner=runner,validation_started=False,startup_status=None,
                scope='diagnostic prefill cutoff-tie rule only',
                formal_eligible=False,full_model_quality_qualified=False)
    return status()


def status():
    if _STATE is None:return dict(active=False)
    s=_STATE
    # Explicit post-request RPC is the only synchronization/host readout.
    import torch
    perstream=s['sticky'].detach().cpu().tolist()
    values=[max((x[0]for x in perstream),default=0)]+[sum(x[i]for x in perstream)for i in[1,2,3]]
    guards=bool((s['data'][:,:GUARD]==-17171).all().item()and(s['data'][:,-GUARD:]==-17171).all().item())
    return dict(active=True,generation=s['generation'],rank=s['rank'],gate=s['gate'],kernel_sha256=s['kernel_sha256'],
                max_rows=MAX_ROWS,max_logits_width=65536,error_code=values[0],calls=values[1],rows=values[2],ambiguous_rows=values[3],
                python_failures=list(s['failures']),scratch_guards=guards,
                qualification_status_ok=s['validation_started']and values[0]==0 and not s['failures']and guards,
                validation_started=s['validation_started'],startup_status_retained=s['startup_status'],
                private_stream_slots=STREAM_SLOTS,observed_streams=dict(s['streams']),per_stream_counters=perstream,
                formal_eligible=False,full_model_quality_qualified=False,decode_repaired=False,
                hot_path_host_sync=False,original_selector_calls_per_invocation=1)


def begin_validation():
    require(_STATE is not None,'Stable selector not installed')
    s=_STATE
    require(not s['validation_started'],'Validation epoch can begin exactly once; no failure reset')
    runner=s['runner']
    require(getattr(runner,'model',None)is not None and getattr(runner,'cudagraph_manager',None)is not None,'Root must wait service readiness/model/capture before validation')
    require(not runner.req_states.req_id_to_index,'Begin validation before ANY real request; active/request state must be empty')
    before=status()
    require(not s['failures']and before['scratch_guards'],'Startup Python/guard failure cannot be waived')
    # Startup fake-profile/capture metadata is a separate retained epoch.
    # Original repair math never bypassed. Explicit root readiness boundary only.
    s['startup_status']=before
    s['sticky'].zero_()
    s['validation_started']=True
    return dict(startup_status_retained=before,after=status(),validation_started=True,
                original_kernel_not_bypassed=True,reset_only_once=True)


def export_status(directory=None):
    result=status()
    if directory is not None:
        p=Path(directory).resolve()
        require(p.parent==PACKAGE.parents[2]/'results'/_STATE['generation']and p.name.startswith('stable-status-'),'Own fresh generation status directory')
        p.mkdir(exist_ok=True)
        with(p/('rank'+str(_STATE['rank'])+'.json')).open('x')as f:json.dump(result,f,indent=2)
    return result
