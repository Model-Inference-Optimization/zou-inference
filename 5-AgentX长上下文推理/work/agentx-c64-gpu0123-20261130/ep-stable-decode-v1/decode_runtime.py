"""Optional process-local native-decode-once repair; requires passed new gate."""
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
from decode_contracts import PARENT,PACKAGE,PARENT_MANIFEST,PRIMITIVE,PRIMITIVE_MANIFEST,KERNEL_SHA,require,verify_package,receipt,width_bound

_STATE=None
ROWS=8576
SLOTS=8
GUARD=1024


def install(worker):
    global _STATE
    require(_STATE is None and os.environ.get('TASK4_STABLE_DECODE')=='1','Fresh explicit stable decode child')
    verify_package(PARENT,PARENT_MANIFEST);verify_package(PRIMITIVE,PRIMITIVE_MANIFEST)
    own=PACKAGE/'manifest.json'
    require(sha256(own.read_bytes()).hexdigest()==os.environ.get('TASK4_STABLE_DECODE_SHA256'),'Exact decode package optin')
    for name,h in json.loads(own.read_text())['files'].items():require(sha256((PACKAGE/name).read_bytes()).hexdigest()==h,'Decode package drift '+name)
    for name,e in json.loads((PACKAGE/'native-pins.json').read_text()).items():
        require(sha256(Path(name).read_bytes()).hexdigest()==e['sha256'],'Actual decode native/source drift '+name)
    gate=receipt(os.environ['TASK4_STABLE_DECODE_GATE'])
    require(gate['sha256']==os.environ.get('TASK4_STABLE_DECODE_GATE_SHA256'),'Decode gate changed')
    c=worker.vllm_config;p=c.parallel_config
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3','Only physical0123')
    require((p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)==(1,4,1)and p.enable_expert_parallel and not p.enable_dbo,'Exact EPdet TP1DP4 noDBO')
    require(p.decode_context_parallel_size==p.prefill_context_parallel_size==1,'NoDCP/PCP')
    require(c.model_config.model=='/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731'and c.model_config.hf_config.index_topk==512,'Exact0731 C4 model')
    require(c.scheduler_config.max_num_batched_tokens==ROWS and c.kernel_config.sparse_indexer_topk_backend=='auto','Exact8576 auto selector')
    require(c.attention_config.resolve_indexer_logits_dtype('float32')=='float32','OriginalFP32 indexer scores')
    require(c.attention_config.resolve_indexer_kv_dtype('fp8')=='fp8','OriginalFP8 indexer')
    runner=worker.model_runner
    require(getattr(runner,'model',None)is None and getattr(runner,'cudagraph_manager',None)is None,'Allocate beforemodel/profile/capture')
    from vllm.model_executor.layers import indexer_topk as module
    from vllm.platforms import current_platform
    require(current_platform.is_device_capability_family(120),'ExactSM120 only')
    original=module.SparseIndexerTopk.forward
    require(not getattr(original,'_task4_stable_decode',False),'Unwrapped original decode dispatcher')
    import torch
    from vllm.triton_utils import triton
    from repair import load,repair
    from status_kernel import aggregate
    kernel=load()
    data=torch.full((SLOTS,ROWS*4+2*GUARD),-17171,dtype=torch.int32,device=runner.device)
    scratch=data[:,GUARD:GUARD+ROWS*4].view(SLOTS,ROWS,4)
    zero_starts=torch.zeros((SLOTS,ROWS),dtype=torch.int32,device=runner.device)
    sticky=torch.zeros((SLOTS,4),dtype=torch.int64,device=runner.device)
    streams={};failures=[]
    @wraps(original)
    def call(self,logits,seq_lens,next_n,output,topk_tokens,max_seq_len):
        try:
            n=logits.shape[0]
            require(0<=n<=ROWS and topk_tokens==512 and logits.dtype==torch.float32 and logits.ndim==2 and logits.stride(1)==1,'Bounded actualdecode FP32K512 ABI')
            require(self.resolve_backend(logits,topk_tokens,n)=='persistent','ActualSM120auto mustresolve persistent')
            require(output.dtype==torch.int32 and output.shape==(n,512)and output.is_contiguous(),'Native persistent destination contiguous')
            # Validate source host geometry, but never specialize repair to a
            # capture-time host maximum: later graph replays may grow context.
            width_bound(logits.shape[1],max_seq_len)
            bound=logits.shape[1]
            # Same original host max goes unchanged to native. Full reserved
            # score width plus dynamic row_ends stays graph-stable.
            # The current native-spec path has one effective length per score
            # row. Only accept that actual source view branch: the alternative
            # _row_ends expansion allocates tensors and needs a separate gate.
            require(seq_lens.numel()==n,'Exact native per-row effective lengths; no extra allocation branch')
            ends=self._row_ends(seq_lens,next_n,n)
            require(ends.shape==(n,)and ends.dtype==torch.int32,'Exact actual native row_ends')
            stream=int(torch.cuda.current_stream(logits.device).cuda_stream)
            if stream not in streams:
                require(len(streams)<SLOTS,'Atmost8 preallocated private streams');streams[stream]=len(streams)
            slot=streams[stream]
            result=original(self,logits,seq_lens,next_n,output,topk_tokens,max_seq_len)
            repair(kernel,logits[:,:bound],zero_starts[slot,:n],ends,output,scratch[slot,:n])
            if n:aggregate[(1,)](scratch[slot],sticky[slot],n,triton.next_power_of_2(n),num_warps=8)
            return result
        except BaseException as error:
            failures.append(type(error).__name__+': '+str(error));raise
    call._task4_stable_decode=True
    module.SparseIndexerTopk.forward=call
    _STATE=dict(active=True,generation=os.environ['TASK4_LAUNCH_GENERATION'],rank=p.data_parallel_rank,
        data=data,scratch=scratch,starts=zero_starts,sticky=sticky,streams=streams,failures=failures,gate=gate,
        original=original,wrapper=call,runner=runner,validation_started=False,startup=None)
    return status()


def status():
    if _STATE is None:return dict(active=False)
    s=_STATE
    values=s['sticky'].detach().cpu().tolist()
    guards=bool((s['data'][:,:GUARD]==-17171).all().item()and(s['data'][:,-GUARD:]==-17171).all().item())
    error=max((v[0]for v in values),default=0)
    return dict(active=True,generation=s['generation'],rank=s['rank'],error_code=error,
        calls=sum(v[1]for v in values),rows=sum(v[2]for v in values),ambiguous_rows=sum(v[3]for v in values),
        guards=guards,failures=list(s['failures']),streams=dict(s['streams']),gate=s['gate'],
        validation_started=s['validation_started'],startup_status_retained=s['startup'],
        qualification_status_ok=s['validation_started']and error==0 and guards and not s['failures'],
        native_calls=1,prefill_parent_unchanged=True,hot_path_host_sync=False,
        formal_eligible=False,full_model_quality_qualified=False)


def begin_validation():
    require(_STATE is not None and not _STATE['validation_started'],'Begin once only')
    s=_STATE;r=s['runner']
    require(getattr(r,'model',None)is not None and getattr(r,'cudagraph_manager',None)is not None and not r.req_states.req_id_to_index,'Ready beforeANYrealrequest')
    before=status();require(before['guards']and not before['failures'],'Startupguard/Python failure cannot be waived')
    s['startup']=before;s['sticky'].zero_();s['validation_started']=True
    return dict(startup=before,after=status())
