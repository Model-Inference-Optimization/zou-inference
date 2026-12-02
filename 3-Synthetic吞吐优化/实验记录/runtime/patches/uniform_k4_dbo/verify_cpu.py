"""CPU gate against pinned real descriptor, consensus and request-slice source."""
from pathlib import Path
from types import SimpleNamespace as S,MethodType
from dataclasses import dataclass,replace
from collections import defaultdict
import ast,copy,itertools,enum,bisect,json,sys,hashlib
import torch
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from uniform_k4_dbo import runtime as candidate
from balanced_k4_20261115 import ragged_overlay
V=candidate.V
for rel,digest in candidate.PINS.items():assert hashlib.sha256((V/rel).read_bytes()).hexdigest()==digest
ns=dict(__name__=__name__,torch=torch,np=np,enum=enum,bisect=bisect,
        dataclass=dataclass,replace=replace,defaultdict=defaultdict,
        product=itertools.product,groupby=itertools.groupby,
        cdiv=lambda a,b:(a+b-1)//b,
        get_pp_group=lambda:S(is_first_rank=True,is_last_rank=True),
        current_platform=S(get_global_graph_pool=lambda:None),
        is_breakable_cudagraph_enabled=lambda c:False)
def nodes(rel,names,cls=None):
 t=ast.parse((V/rel).read_text())
 body=next(n for n in t.body if isinstance(n,ast.ClassDef) and n.name==cls).body if cls else t.body
 return [copy.deepcopy(n) for n in body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
def execute(nodes,rel):
 mod=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),*nodes],type_ignores=[])
 exec(compile(ast.fix_missing_locations(mod),str(V/rel),"exec"),ns)
execute(nodes("config/compilation.py",{"CUDAGraphMode","decode_cudagraph_capture_shapes","decode_cudagraph_capture_max_tokens","varlen_decode_cudagraph_capture_grid"}),"config/compilation.py")
execute(nodes("v1/worker/ubatch_utils.py",{"get_num_ubatches","check_ubatch_thresholds"}),"v1/worker/ubatch_utils.py")
execute(nodes("config/vllm.py",{"get_varlen_decode_cudagraph_token_sizes"},"VllmConfig"),"config/vllm.py")
rel="v1/worker/gpu/cudagraph_utils.py"
execute(nodes(rel,{"BatchExecutionDescriptor","_is_compatible"}),rel)
cl=ast.ClassDef(name="Manager",bases=[],keywords=[],body=nodes(rel,{"__init__","_build_lora_dispatch_map","_resolve_effective_loras","_maybe_ubatch_twin","_init_candidates","dispatch"},"CudaGraphManager"),decorator_list=[])
execute([cl],rel)
Mode=ns["CUDAGraphMode"];Desc=ns["BatchExecutionDescriptor"];Manager=ns["Manager"]
cfg=S(parallel_config=S(tensor_parallel_size=1,data_parallel_size=4,pipeline_parallel_size=1,
 enable_expert_parallel=True,enable_dbo=True,all2all_backend="allgather_reducescatter",
 enable_fault_tolerance=False,enable_eplb=False,use_ubatching=True,num_ubatches=2,
 dbo_decode_token_threshold=256,dbo_prefill_token_threshold=256),
 scheduler_config=S(max_num_seqs=32,max_num_batched_tokens=8576),lora_config=None,
 cache_config=S(use_kda_recoverssm=False),uniform_decode_query_len=5,performance_mode="throughput",
 compilation_config=S(prefill_cudagraph_capture_token_sizes=[],decode_cudagraph_capture_request_sizes=list(range(1,33)),
 max_decode_cudagraph_capture_requests=32,max_decode_cudagraph_capture_tokens=160,max_cudagraph_capture_size=160))
cfg.get_varlen_decode_cudagraph_token_sizes=MethodType(ns["get_varlen_decode_cudagraph_token_sizes"],cfg)
base=Manager(cfg,torch.device("cpu"),Mode.FULL_DECODE_ONLY,{5:32},varlen_decode=True,ubatch_runner=object())
base._graphs_captured=True
Manager._init_candidates=candidate.make_init(Manager._init_candidates,Desc,Mode)
Manager.dispatch=candidate.make_dispatch(Manager.dispatch,Mode)
test=Manager(cfg,torch.device("cpu"),Mode.FULL_DECODE_ONLY,{5:32},varlen_decode=True,ubatch_runner=object());test._graphs_captured=True
draft=Manager(cfg,torch.device("cpu"),Mode.FULL_DECODE_ONLY,{4:32},ubatch_runner=None);draft._graphs_captured=True
assert not hasattr(draft,"_syn_k4_twins")
assert len(test._syn_k4_twins)==len(candidate.VALID_REQS)
assert len(test._capture_descs[Mode.FULL])==len(base._capture_descs[Mode.FULL])+len(candidate.VALID_REQS)
for n,d in test._syn_k4_twins.items():
 assert d.num_reqs==n and d.num_tokens==5*n and d.uniform_token_count==d.max_query_len==5 and d.num_ubatches==2
 # Both lanes' global packet shapes stay in the qualified row catalogue.
 assert n*10 in (140,160,180,200,220,240,260,280,300,320)
dispatch=0
for n in range(1,34):
 for total in range(0,min(5*n+2,164)):
  for bound in (None,1,4,5,6):
   for q in (None,1,4,5):
    a=base.dispatch(n,total,q,0,bound);b=test.dispatch(n,total,q,0,bound)
    assert a==b
    dispatch+=1
for n in range(1,33):
 d=test.dispatch(n,5*n,5,0,5,2)
 assert (d.cg_mode==Mode.FULL)==(n in candidate.VALID_REQS)
# Execute original DP signature with the existing ragged body and candidate branch.
rel="v1/worker/gpu/dp_utils.py";execute(nodes(rel,{"DPSyncState"}),rel)
Sync=ns["DPSyncState"];ns["should_skip_dp_coordination"]=lambda:False
@dataclass(frozen=True)
class RaggedSync(Sync):
 task3_lane_counts:tuple=()
ns["DPSyncState"]=Sync
ns["_task3_ragged_plan"]=lambda counts,n:ragged_overlay._record_plan(counts,n)
ns["_task3_ragged_sync"]=RaggedSync
original_node=ragged_overlay.transformed_node()
sync=candidate.compiled_sync(ns,original_node)
def matrix(n=16,q=5):
 return torch.tensor([[n*q]*4,[Mode.FULL.value]*4,[q]*4,[q]*4,[1]*4,[n]*4,[0]*4],dtype=torch.int32)
cases=0
for n in range(0,33):
 m=matrix(n)
 for rank in range(4):
  ns["get_dp_group"]=lambda:S(cpu_all_reduce_=lambda t:t.copy_(m))
  d,s=sync(test,test.dispatch(n,n*5,5,0,5),n*5,n,5,4,rank,max_query_len=5,
   parallel_config=cfg.parallel_config,allow_ubatching=True,uniform_decode=True)
  assert (d.num_ubatches==2)==(n in candidate.VALID_REQS)
  if n in candidate.VALID_REQS:assert d.cg_mode==Mode.FULL and not s.eager and s.uniform_token_count==5
  cases+=1
# Every changed field that violates the shape consensus must fall back.
mutations=0
for row in range(7):
 for rank in range(4):
  values=range(0,10) if row in (1,2,3,4,6) else range(0,170)
  for val in values:
   m=matrix()
   if row==6:continue # skip_drafts does not change geometry
   if val==int(m[row,rank]):continue
   m[row,rank]=val
   if row==1 and val!=Mode.FULL.value:
    assert candidate.choose(m,test,Mode,Sync,False) is None
   elif row!=1:
    assert candidate.consensus(m) is None,(row,rank,val)
   mutations+=1
# Request-boundary slicing from the native implementation.
execute(nodes("v1/worker/ubatch_utils.py",{"UBatchSlice","_pad_out_ubatch_slices","maybe_create_ubatch_slices"}),"v1/worker/ubatch_utils.py")
execute(nodes("v1/worker/gpu/ubatch_utils.py",{"create_ubatch_slices"}),"v1/worker/gpu/ubatch_utils.py")
slices=0
for n in candidate.VALID_REQS:
 inp=S(num_tokens_after_padding=5*n,num_tokens=5*n,num_scheduled_tokens=np.full(n,5,dtype=np.int32),num_reqs=n,num_reqs_after_padding=n)
 ss=ns["create_ubatch_slices"](inp,2,5)
 assert [(x.request_slice.start,x.request_slice.stop) for x in ss]==[(0,n//2),(n//2,n)]
 assert [x.num_tokens for x in ss]==[5*n//2]*2
 assert np.array_equal(np.concatenate([np.arange(x.token_slice.start,x.token_slice.stop) for x in ss]),np.arange(5*n))
 slices+=1
assert not torch.cuda.is_initialized()
out=dict(passed=True,CPU_only=True,original_dispatch_cases=dispatch,consensus_cases=cases,invalid_shape_mutations=mutations,
 native_request_boundary_slices=slices,extra_GPU_collectives=0,cuda_initialized=False,GPU_numerical_gate=False,
 source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")})
with (HERE/"cpu-evidence.json").open("x") as f:json.dump(out,f,indent=2)
print(json.dumps(out,indent=2))
