"""Fresh explicit DBO selector installer; same passed native-once repair math."""
from functools import wraps
import importlib.util,inspect,json,os
from pathlib import Path

_STATE=None
ROWS=8576;SLOTS=8;GUARD=1024


def require(ok,message):
    if not ok:raise RuntimeError(message)
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def install(worker,prefill_receipt,decode_receipt):
    global _STATE
    require(_STATE is None,'Fresh DBO selectors only')
    from .contracts import W,verify,sha
    verify()
    # Run unchanged receipt validators, no copied weaker acceptance rule.
    pg=load('_nativedbo_prefill_contract',W/'ep-stable-cutoff-v2/contracts.py').receipt(prefill_receipt)
    dc=load('_nativedbo_decode_contract',W/'ep-stable-decode-v1/decode_contracts.py');dg=dc.receipt(decode_receipt)
    primitive=load('_nativedbo_passed_primitive',W/'stable-cutoff-primitive-v2/kernel.py')
    import torch
    from vllm.triton_utils import triton
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers import indexer_topk
    from vllm.platforms import current_platform
    from .status_kernel import aggregate
    p=worker.vllm_config.parallel_config;r=worker.model_runner
    require(p.enable_dbo and p.num_ubatches==2 and p.tensor_parallel_size==1 and p.data_parallel_size==4 and p.enable_expert_parallel,'Fresh2DBO nativeEP contract')
    require(getattr(r,'model',None)is None and getattr(r,'cudagraph_manager',None)is None,'Before model/graphs')
    require(current_platform.is_device_capability_family(120),'ExactSM120')
    native_prefill=ops.top_k_per_row_prefill;native_decode=indexer_topk.SparseIndexerTopk.forward
    require(not getattr(native_prefill,'_task4_canonical_topk',False)and not getattr(native_prefill,'_nativedbo_selector',False),'Unwrapped native prefill only')
    require(not getattr(native_decode,'_task4_stable_decode',False)and not getattr(native_decode,'_nativedbo_selector',False),'Unwrapped native decode only')
    require(Path(inspect.getsourcefile(native_prefill)).resolve()==Path(ops.__file__).resolve(),'Actual native prefill selector origin')
    require(Path(inspect.getsourcefile(native_decode)).resolve()==Path(indexer_topk.__file__).resolve(),'Actual native decode selector origin')
    buffers={}
    for mode in('prefill','decode'):
        data=torch.full((SLOTS,ROWS*4+2*GUARD),-17171,dtype=torch.int32,device=r.device)
        buffers[mode]=dict(data=data,scratch=data[:,GUARD:GUARD+ROWS*4].view(SLOTS,ROWS,4),sticky=torch.zeros((SLOTS,4),dtype=torch.int64,device=r.device),starts=torch.zeros((SLOTS,ROWS),dtype=torch.int32,device=r.device),streams={})
    failures=[]
    def repair(mode,logits,starts,ends,output):
        rows,width=logits.shape
        require(0<=rows<=ROWS and logits.dtype==torch.float32 and logits.stride(1)==1,'BoundedFP32 scoring rows')
        require(1<=width<=(65536 if mode=='prefill'else 81920),'Passed mode width')
        require(output.shape==(rows,512)and output.dtype==torch.int32 and output.is_contiguous(),'Nativeint32K512 destination')
        require(starts.shape==ends.shape==(rows,)and starts.dtype==ends.dtype==torch.int32,'Actual row mask ABI')
        stream=int(torch.cuda.current_stream(logits.device).cuda_stream);b=buffers[mode]
        if stream not in b['streams']:
            require(len(b['streams'])<SLOTS,'Atmost8 private preallocated streams');b['streams'][stream]=len(b['streams'])
        slot=b['streams'][stream];status=b['scratch'][slot,:rows]
        if width<=65536:primitive.repair(logits,starts,ends,output,status)
        elif rows:primitive._repair[(rows,)](logits,starts,ends,output,status,width,logits.stride(0),1,triton.next_power_of_2(width),num_warps=8)
        if rows:aggregate[(1,)](status,b['sticky'][slot],rows,triton.next_power_of_2(rows),num_warps=8)
    @wraps(native_prefill)
    def prefill(logits,starts,ends,output,rows,stride0,stride1,topk):
        try:
            require(rows==logits.shape[0]and topk==512 and stride0==logits.stride(0)and stride1==logits.stride(1)==1,'NativeprefillstrideK512')
            value=native_prefill(logits,starts,ends,output,rows,stride0,stride1,topk);repair('prefill',logits,starts,ends,output);return value
        except BaseException as error:failures.append('prefill '+type(error).__name__+': '+str(error));raise
    @wraps(native_decode)
    def decode(self,logits,seq_lens,next_n,output,topk_tokens,max_seq_len):
        try:
            n=logits.shape[0];require(topk_tokens==512 and self.resolve_backend(logits,topk_tokens,n)=='persistent','NativepersistentK512')
            dc.width_bound(logits.shape[1],max_seq_len);require(seq_lens.numel()==n,'Native perrow length branch only')
            ends=self._row_ends(seq_lens,next_n,n)
            b=buffers['decode'];stream=int(torch.cuda.current_stream(logits.device).cuda_stream)
            if stream not in b['streams']:
                require(len(b['streams'])<SLOTS,'Atmost8 private decode streams');b['streams'][stream]=len(b['streams'])
            starts=b['starts'][b['streams'][stream],:n]
            value=native_decode(self,logits,seq_lens,next_n,output,topk_tokens,max_seq_len);repair('decode',logits,starts,ends,output);return value
        except BaseException as error:failures.append('decode '+type(error).__name__+': '+str(error));raise
    prefill._nativedbo_selector=True;decode._nativedbo_selector=True
    ops.top_k_per_row_prefill=prefill;indexer_topk.SparseIndexerTopk.forward=decode
    _STATE=dict(buffers=buffers,failures=failures,runner=r,rank=p.data_parallel_rank,generation=os.environ['TASK4_LAUNCH_GENERATION'],prefill_gate=pg,decode_gate=dg,validation_started=False,startup=None)
    return status()


def status():
    if _STATE is None:return dict(active=False)
    s=_STATE;result=dict(active=True,rank=s['rank'],generation=s['generation'],validation_started=s['validation_started'],failures=list(s['failures']),formal_eligible=False,modes={})
    for mode,b in s['buffers'].items():
        values=b['sticky'].detach().cpu().tolist();guards=bool((b['data'][:,:GUARD]==-17171).all().item()and(b['data'][:,-GUARD:]==-17171).all().item())
        result['modes'][mode]=dict(error_code=max(x[0]for x in values),calls=sum(x[1]for x in values),rows=sum(x[2]for x in values),guards=guards,streams=dict(b['streams']))
    result['qualification_status_ok']=s['validation_started']and not s['failures']and all(x['error_code']==0 and x['guards']for x in result['modes'].values())
    result['startup_status_retained']=s['startup'];return result


def begin_validation():
    require(_STATE is not None and not _STATE['validation_started'],'Exactlyonce diagnostic boundary')
    s=_STATE;r=s['runner'];require(getattr(r,'model',None)is not None and getattr(r,'cudagraph_manager',None)is not None and not r.req_states.req_id_to_index,'READY beforeANYrealrequest')
    prior=status();require(not s['failures']and all(x['guards']for x in prior['modes'].values()),'StartupPython/guard failure cannot be waived')
    s['startup']=prior
    for b in s['buffers'].values():b['sticky'].zero_()
    s['validation_started']=True;return status()
