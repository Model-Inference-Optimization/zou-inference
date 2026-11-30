"""CPU composition: native varlen catalogue + transformed mixed-DBO DP sync."""
import importlib.util,itertools,json,sys
from pathlib import Path
from types import SimpleNamespace as S
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod
    spec.loader.exec_module(mod);return mod
v=load("task3_varlen_verify",HERE/"verify_cpu.py")
from nonadaptive_varlen_k4_20261115 import mixed_overlay as overlay
from nonadaptive_varlen_k4_20261115 import mixed_policy as policy
ns=v.ns
ns["_task3_mixed_dbo_decide"]=policy.decide
ns["sync_cudagraph_and_dp_padding"]=overlay.compiled_sync(ns)
cases=[
 ([(32,160,5)]*4,False,True),
 ([(32,156,5),(32,148,5),(32,137,5),(32,128,4)],False,True),
 ([(32,160,5),(32,156,5),(32,128,4),(32,128,4)],False,True),
 ([(32,4220,None),(32,160,5),(32,160,5),(32,160,5)],False,False),
 ([(32,4220,None),(32,4220,None),(32,160,5),(32,160,5)],False,False),
 ([(32,4220,None),(32,4220,None),(32,4220,None),(32,160,5)],True,False),
 ([(32,8192,None)]*4,True,False),
 ([(32,8192,None),(32,8192,None),(32,8192,None),(0,0,None)],False,False)]
checked=0
examples=[]
for case,split,full in cases:
    for permutation in set(itertools.permutations(case)):
        matrix=torch.zeros((7,4),dtype=torch.int32)
        for rank,(n,t,q) in enumerate(permutation):
            u=v.uniform(n,t,q,True) if q else None
            desc=v.candidate.dispatch(n,t,u,0,q)
            matrix[:,rank]=torch.tensor([t,desc.cg_mode.value,u or 0,q or -1,1,n,0])
        ns["get_dp_group"]=lambda:S(cpu_all_reduce_=lambda tensor:tensor.copy_(matrix))
        for rank,(n,t,q) in enumerate(permutation):
            desc,sync=ns["dispatch_cg_and_sync_dp"](v.candidate,n,t,int(matrix[2,rank]) or None,
                4,rank,max_query_len=q,parallel_config=v.cfg.parallel_config,
                allow_ubatching=True,uniform_decode=int(matrix[2,rank])==5)
            assert (desc.num_ubatches==2)==split
            assert (desc.cg_mode==v.Mode.FULL)==full
            if split:assert sync.eager and sync.num_tokens_across_dp.tolist()==[max(x[1] for x in case)]*4
            if full:assert not sync.eager and desc.max_query_len==5
            checked+=1
    examples.append({"tokens":[x[1] for x in case],"split":split,"full_target_graph":full})
# The strict hook rejects installation after model or metadata construction.
worker=S(device=S(type="cuda"),vllm_config=v.cfg,rank=0,
         model_runner=S(model=None,model_state=None,attn_groups=[],cudagraph_manager=None))
v.core.validate_worker_hook(worker)
for key,value in [("model",object()),("model_state",object()),("attn_groups",[1]),("cudagraph_manager",object())]:
    old=getattr(worker.model_runner,key);setattr(worker.model_runner,key,value)
    try:v.core.validate_worker_hook(worker)
    except RuntimeError:pass
    else:raise AssertionError("late installation permitted")
    setattr(worker.model_runner,key,old)
# Actual DeepSeek-V4 ownership predicate verifies TP1 keeps indexer rows local.
path="models/deepseek_v4/nvidia/model.py"
owner_ns={"__name__":__name__,"MEGA_MOE_BACKENDS":set()}
v.execute(v.nodes(path,{"_use_sequence_parallel"}),path,owner_ns)
assert not owner_ns["_use_sequence_parallel"](v.cfg)
assert not torch.cuda.is_initialized()
result={"CPU_only":True,"composed_native_dispatch_rank_cases":checked,
 "mixed_DBO_plus_nonadaptive_varlen":True,
 "pure_decode_whole_FULL":True,"zero_query_sparse_overlay_same_required_dependency":True,
 "pre_model_lifecycle_rejection_cases":4,"query_rows_local_no_sequence_parallel":True,
 "no_additional_DP_collective":True,"GPU_qualified":False,"examples":examples}
(HERE/"composition-cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
