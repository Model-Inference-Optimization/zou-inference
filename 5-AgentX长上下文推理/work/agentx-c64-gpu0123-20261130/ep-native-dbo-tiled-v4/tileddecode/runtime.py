"""One exact decode-repair substitution; nativeonce+prefill stay parent."""
from functools import wraps
import ast,importlib.util,os
from pathlib import Path
from types import FunctionType
from .contracts import PARENT,PRIMITIVE,SELECTORS_SHA,verify,receipt,sha,require

_STATE=None
MAX_ROWS=8576;WIDTH=81920;TILES=80;SLOTS=8;GUARD=1024
OLD="value=native_decode(self,logits,seq_lens,next_n,output,topk_tokens,max_seq_len);repair('decode',logits,starts,ends,output);return value"
NEW="value=native_decode(self,logits,seq_lens,next_n,output,topk_tokens,max_seq_len);_tiled_decode_repair(logits,starts,ends,output,repair);return value"


def adapted_install_source(raw):
    require(raw.count(OLD)==1,'Exact one parent decode repair anchor')
    changed=raw.replace(OLD,NEW,1);require(changed.replace(NEW,OLD,1)==raw,'One reversible decode repair substitution only')
    tree=ast.parse(changed);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='install')
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    return ast.fix_missing_locations(ast.Module(body=[future,node],type_ignores=[]))


def guarded(torch,shape,dtype,device):
    size=1
    for n in shape:size*=n
    storage=torch.full((size+2*GUARD,),-17171,dtype=dtype,device=device)
    return storage,storage[GUARD:-GUARD].view(shape)


def install_before_parent(worker):
    global _STATE
    require(_STATE is None and os.environ.get('TASK4_TILED_DECODE')=='1','Fresh explicit tiled decode child')
    verify();gate=receipt(os.environ['TASK4_TILED_DECODE_GATE'],os.environ['TASK4_TILED_DECODE_GATE_SHA256'])
    from nativedbo import selectors
    require(sha(selectors.__file__)==SELECTORS_SHA and selectors._STATE is None,'Exact uninitialized nativeDBO selector parent')
    import torch
    from vllm.triton_utils import triton
    from nativedbo.status_kernel import aggregate
    runner=worker.model_runner
    require(getattr(runner,'model',None)is None and getattr(runner,'cudagraph_manager',None)is None,'Allocate before model/profile/graphs')
    spec=importlib.util.spec_from_file_location('_exact_tiled_repair_v2',PRIMITIVE/'kernel.py');kernel=importlib.util.module_from_spec(spec);spec.loader.exec_module(kernel)
    allocations=[];slots=[]
    for index in range(SLOTS):
        buffers=[]
        for shape,dtype in[((MAX_ROWS,),torch.float32),((MAX_ROWS,4),torch.int32),((MAX_ROWS,TILES,3),torch.int32),((MAX_ROWS,512),torch.int32),((MAX_ROWS,4),torch.int32)]:
            storage,view=guarded(torch,shape,dtype,runner.device);allocations.append(storage);buffers.append(view)
        slots.append(dict(buffers=tuple(buffers[:4]),status=buffers[4]))
    sticky=torch.zeros((SLOTS,4),device=runner.device,dtype=torch.int64);streams={};failures=[]
    state=dict(allocations=allocations,slots=slots,sticky=sticky,streams=streams,failures=failures,gate=gate,runner=runner,
        rank=worker.vllm_config.parallel_config.data_parallel_rank,generation=os.environ['TASK4_LAUNCH_GENERATION'],validation_started=False,startup=None,fallback_calls=0)
    def repair(logits,starts,ends,output,parent_repair):
        try:
            rows,width=logits.shape
            # Smaller width dispatch keeps the exact parent implementation;
            # never make a noncontiguous maxwidth slice or allocate hot.
            if width!=WIDTH:
                state['fallback_calls']+=1;return parent_repair('decode',logits,starts,ends,output)
            require(0<=rows<=MAX_ROWS,'Bounded actual tiled decode rows')
            stream=int(torch.cuda.current_stream(logits.device).cuda_stream)
            if stream not in streams:
                require(len(streams)<SLOTS,'Atmost8 private tiled scoring streams');streams[stream]=len(streams)
            index=streams[stream];slot=slots[index]
            buffers=tuple(x[:rows]for x in slot['buffers']);status=slot['status'][:rows]
            result=kernel.repair(logits,starts,ends,output,status,buffers)
            if rows:aggregate[(1,)](status,sticky[index],rows,triton.next_power_of_2(rows),num_warps=8)
            return result
        except BaseException as error:failures.append(type(error).__name__+': '+str(error));raise
    original=selectors.install
    require(original.__globals__ is vars(selectors)and not original.__closure__,'Exact plain parent installer required')
    node=adapted_install_source(Path(selectors.__file__).read_text());scope=dict(vars(selectors))
    exec(compile(node,str(Path(__file__).with_name('adapted_parent_selectors.py')),'exec'),scope)
    changed=FunctionType(scope['install'].__code__,vars(selectors),original.__name__,original.__defaults__)
    changed.__kwdefaults__=original.__kwdefaults__
    require('_tiled_decode_repair'not in vars(selectors),'No existing child selector binding')
    selectors._tiled_decode_repair=repair;selectors.install=changed
    _STATE=state;return dict(active=True,gate=gate,preallocated_streams=SLOTS,decode_width=WIDTH,prefill_parent_unchanged=True)


def status():
    if _STATE is None:return dict(active=False)
    s=_STATE;values=s['sticky'].detach().cpu().tolist();guards=all(bool((x[:GUARD]==-17171).all().item()and(x[-GUARD:]==-17171).all().item())for x in s['allocations'])
    error=max(x[0]for x in values)
    return dict(active=True,rank=s['rank'],generation=s['generation'],gate=s['gate'],error_code=error,calls=sum(x[1]for x in values),rows=sum(x[2]for x in values),ambiguous_rows=sum(x[3]for x in values),guards=guards,failures=list(s['failures']),streams=dict(s['streams']),fallback_calls=s['fallback_calls'],
        validation_started=s['validation_started'],qualification_status_ok=s['validation_started']and error==0 and guards and not s['failures'],startup_status_retained=s['startup'],fullwidth=WIDTH,prefill_parent_unchanged=True,formal_eligible=False)


def begin_validation():
    require(_STATE is not None and not _STATE['validation_started'],'Onceonly tiled validation boundary')
    s=_STATE;r=s['runner'];require(getattr(r,'model',None)is not None and getattr(r,'cudagraph_manager',None)is not None and not r.req_states.req_id_to_index,'ReadybeforeANYrealrequest')
    before=status();require(before['guards']and not before['failures'],'Startupguard/Python failure cannot be waived')
    s['startup']=before;s['sticky'].zero_();s['validation_started']=True;return status()
