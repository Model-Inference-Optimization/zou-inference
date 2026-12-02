"""Execute pinned dispatch and DP metadata on CPU; never initialize CUDA."""
from __future__ import annotations
import ast,contextlib,dataclasses,hashlib,importlib.util,itertools,json,random,sys,types
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SITE=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm')
sys.path.insert(0,str(HERE.parent))
import torch
from balanced_k4_20261115 import ragged_overlay
from c64_mixed_unsplit import overlay
from enum import Enum
class Mode(Enum):NONE=0;PIECEWISE=1;FULL=2
module=types.ModuleType('_mixed_cpu_native');sys.modules[module.__name__]=module
ns=module.__dict__
ns.update({'__name__':'_mixed_cpu_native','torch':torch,'dataclass':dataclasses.dataclass,
    'replace':dataclasses.replace,'CUDAGraphMode':Mode,'contextmanager':contextlib.contextmanager})
def nodes(path,names):
    tree=ast.parse(path.read_text());chosen=[n for n in tree.body if getattr(n,'name',None) in names]
    assert len(chosen)==len(names)
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+chosen,type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),str(path)+'::cpu','exec'),ns)
nodes(SITE/'v1/worker/gpu/cudagraph_utils.py',['BatchExecutionDescriptor'])
nodes(SITE/'v1/worker/gpu/dp_utils.py',['DPSyncState','dispatch_cg_and_sync_dp'])
nodes(SITE/'forward_context.py',['_compute_sp_num_tokens','DPMetadata'])
@dataclasses.dataclass(frozen=True)
class RaggedSync(ns['DPSyncState']):task3_lane_counts:tuple=()
Desc=ns['BatchExecutionDescriptor']
class Group:
    dead_dp_ranks=[]
    def __init__(self):self.calls=0;self.rows=None
    def cpu_all_reduce_(self,tensor):
        self.calls+=1;tensor.copy_(self.rows)
group=Group()
ns.update(should_skip_dp_coordination=lambda:False,get_dp_group=lambda:group,
    get_num_ubatches=lambda p:p.num_ubatches)
baseline=ragged_overlay.compiled_sync(ns,RaggedSync)
candidate=overlay.wrap_sync(baseline)
class Graph:
    def dispatch(self,nreq,ntok,uniform,*args,**kwargs):
        return Desc(Mode.FULL,ntok,nreq,uniform,max_query_len=kwargs.get('max_query_len'))
graph=Graph();checks=0;changed=0;native=0;reuse=0
rng=random.Random(1128)
counts_list=[(n,n,n,n) for n in range(1,161)]
for value in [(4250,75,80,70),(8576,160,5,2),(4100,4100,4100,4100),(8192,75,160,5),
              (161,2,2,2),(160,159,5,5),(4100,0,75,5),(4100,1,75,5),(0,0,0,0)]:
    counts_list.extend(sorted(set(itertools.permutations(value))))
counts_list.extend(tuple(rng.choice((2,5,40,75,80,159,160,161,512,4100,4250,8192,8576)) for _ in range(4)) for _ in range(300))
for counts in counts_list:
    group.rows=torch.tensor([counts,[2 if n<=160 else 0 for n in counts],[5 if n<=160 else 0 for n in counts],
       [5 if n<=160 else -1 for n in counts],[1]*4,[min(32,max(1,n//5)) if n else 0 for n in counts],[0]*4],dtype=torch.int32)
    for rank,n in enumerate(counts):
        cfg=types.SimpleNamespace(num_ubatches=2,enable_fault_tolerance=False,data_parallel_size=4,
            data_parallel_rank=rank,use_sequence_parallel_moe=False,is_moe_model=True)
        desired=Desc(Mode.FULL if n<=160 else Mode.NONE,n,int(group.rows[5,rank]),max_query_len=5 if n<=160 else None)
        args=(graph,desired,n,int(group.rows[5,rank]),5 if n<=160 else None,4,rank)
        kw={'parallel_config':cfg,'allow_ubatching':True}
        before=group.calls;bdesc,bstate=baseline(*args,**kw);assert group.calls==before+1
        before=group.calls;desc,state=candidate(*args,**kw);assert group.calls==before+1;checks+=1
        if getattr(bstate,'task3_lane_counts',()):
            assert desc.num_ubatches==1 and desc.cg_mode==Mode.NONE and state.eager
            assert desc.num_tokens==n and not state.task3_lane_counts
            assert state.num_tokens_across_dp.tolist()==list(counts)
            # Actual native runner padding expression and DPMetadata assertions.
            padded=max(n,desc.num_tokens);assert padded==n
            meta=ns['DPMetadata'].make(cfg,padded,state.num_tokens_across_dp)
            with meta.sp_local_sizes(1) as sizes:assert sizes==list(counts)
            assert meta.local_sizes is None
            # Draft-side native agreement reuse must not add another collective.
            before=group.calls
            ns['sync_cudagraph_and_dp_padding']=candidate
            rd,rs=ns['dispatch_cg_and_sync_dp'](graph,int(group.rows[5,rank]),n,None,4,rank,
                parallel_config=cfg,dp_sync_state=state)
            assert rd.cg_mode==Mode.NONE and rd.num_ubatches==1 and rs is state and group.calls==before
            changed+=1;reuse+=1
        else:
            assert desc==bdesc and (state is None)==(bstate is None)
            if state is not None:
                assert torch.equal(state.num_tokens_across_dp,bstate.num_tokens_across_dp)
                assert state.eager==bstate.eager and state.skip_drafts==bstate.skip_drafts
            native+=1
# Consensus not granted by one rank: preserve exact native fallback.
counts=(4250,75,80,70);group.rows=torch.tensor([counts,[0]*4,[0]*4,[-1]*4,[1,1,0,1],[32]*4,[0]*4],dtype=torch.int32)
for rank,n in enumerate(counts):
    cfg=types.SimpleNamespace(num_ubatches=2,enable_fault_tolerance=False)
    args=(graph,Desc(Mode.NONE,n,32),n,32,None,4,rank)
    b,bs=baseline(*args,parallel_config=cfg);d,s=candidate(*args,parallel_config=cfg)
    assert b==d and torch.equal(bs.num_tokens_across_dp,s.num_tokens_across_dp);checks+=1
# Fail closed for malformed agreed lane metadata; pure/native state never changes.
state=RaggedSync(torch.tensor([4250,75,80,70],dtype=torch.int32),None,None,True,32,
    task3_lane_counts=((2125,37,40,35),(2125,38,40,35)))
desc=Desc(Mode.NONE,4250,32,num_ubatches=2)
for bad_desc,bad_state in [
    (dataclasses.replace(desc,cg_mode=Mode.FULL),state),
    (dataclasses.replace(desc,num_ubatches=1),state),
    (desc,dataclasses.replace(state,eager=False)),
    (desc,dataclasses.replace(state,task3_lane_counts=((2125,37,40,35),))),
    (desc,dataclasses.replace(state,task3_lane_counts=((2124,37,40,35),(2125,38,40,35)))),
    (desc,dataclasses.replace(state,num_tokens_across_dp=torch.tensor([9000,75,80,70]))),
]:
    f=overlay.wrap_sync(lambda *a,**k:(bad_desc,bad_state))
    try:f()
    except RuntimeError:checks+=1
    else:raise AssertionError('malformed ragged state accepted')
# Runner branch source witnesses, not copies of the implementation.
runner=ast.parse((SITE/'v1/worker/gpu/model_runner.py').read_text())
cls=next(n for n in runner.body if isinstance(n,ast.ClassDef) and n.name=='GPUModelRunner')
prep=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='prepare_inputs')
assert any(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='num_tokens_after_padding' for t in n.targets)
    and ast.unparse(n.value)=='max(num_tokens, batch_desc.num_tokens)' for n in prep.body)
source=ast.unparse(cls)
for anchor in ['if batch_desc.num_ubatches > 1:', 'num_tokens_across_dp=dp_sync_state and dp_sync_state.num_tokens_across_dp',
               'model_output = self.model(**model_inputs)']:
    assert anchor in source,anchor
checks+=4
pins=overlay.verify_sources()
assert not torch.cuda.is_initialized()
result={'passed':True,'CPU_only':True,'GPU_qualified':False,'checks':checks,'actual_native_dispatch_cases':len(counts_list)*4,
 'mixed_changed_cases':changed,'native_fallback_cases':native,'native_draft_reuse_cases':reuse,
 'extra_collectives':0,'cuda_initialized':False,'sources':pins,
 'script_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}}
(HERE/'cpu-evidence.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k not in ('sources','script_hashes')}))
