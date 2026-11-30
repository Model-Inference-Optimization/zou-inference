"""Reproduce scheduler length clipping and real CUDA-graph dispatch on CPU.

No vLLM, torch, GPU, model or service imports. Methods are AST-extracted from
the pinned installed vLLM source and executed against synthetic descriptors.
"""
import ast
from dataclasses import dataclass
from enum import IntEnum
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
TASK=Path("/home/zoujiarui/aiinfra/task3")
V=TASK/"runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm"
class Mode(IntEnum):
    NONE=0
    FULL=2
ns={"__name__":__name__, "dataclass":dataclass, "CUDAGraphMode":Mode,
    "cdiv":lambda x,y:(x+y-1)//y}
def execute_nodes(nodes, path):
    mod=ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")],level=0),*nodes],type_ignores=[])
    exec(compile(ast.fix_missing_locations(mod),str(path),"exec"),ns)
utils=V/"v1/worker/utils.py"
tree=ast.parse(utils.read_text())
execute_nodes([n for n in tree.body if isinstance(n,ast.FunctionDef)
               and n.name in ("is_uniform_query_len","get_uniform_decode_token_count")],utils)
cg=V/"v1/worker/gpu/cudagraph_utils.py"
tree=ast.parse(cg.read_text())
manager=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="CudaGraphManager")
dispatch=next(n for n in manager.body if isinstance(n,ast.FunctionDef) and n.name=="dispatch")
execute_nodes([n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))
               and n.name in ("BatchExecutionDescriptor","_is_compatible")]+[dispatch],cg)
Desc=ns["BatchExecutionDescriptor"]
uniform=ns["get_uniform_decode_token_count"]
def route(n,tokens,maxq,varlen=False):
    # New phase: exact request sizes 1..32, K3 uniform query count four.
    descs=[None]+[Desc(Mode.FULL,4*i,i,4) for i in range(1,33)]
    # Best log explicitly records 128-token varlen FULL descriptor.
    candidates={(tokens,0):[Desc(Mode.FULL,128,32,None,4)]} if varlen else {}
    manager=SimpleNamespace(_graphs_captured=True,_candidates=candidates,
        _decode_descs={(4,0,1):descs},_resolve_effective_loras=lambda _:0)
    return ns["dispatch"](manager,n,tokens,uniform(n,tokens,maxq,True),0,maxq,1)
scheduler=V/"v1/core/sched/scheduler.py"
tree=ast.parse(scheduler.read_text())
candidates=[n for n in ast.walk(tree) if isinstance(n,ast.Assign)
    and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
    and n.targets[0].id=="num_new_tokens"
    and "self.max_model_len - request.num_computed_tokens" in ast.unparse(n)]
assert len(candidates)==1
clipping=candidates[0]
def cap(maxlen,computed):
    local={"self":SimpleNamespace(max_model_len=maxlen,num_sampled_tokens_per_step=1),
           "request":SimpleNamespace(num_computed_tokens=computed),"num_new_tokens":4}
    exec(compile(ast.Module(body=[clipping],type_ignores=[]),str(scheduler),"exec"),local)
    return local["num_new_tokens"]
rows=[]
for computed in range(132091,132095):
    old,new=cap(132096,computed),cap(132099,computed)
    assert new==4
    before=route(32,31*4+old,4)
    after=route(32,31*4+new,4)
    baseline=route(32,31*4+old,4,varlen=True)
    assert after.cg_mode==Mode.FULL and baseline.cg_mode==Mode.FULL
    assert before.cg_mode==(Mode.FULL if old==4 else Mode.NONE)
    rows.append(dict(computed=computed,old_query=old,new_query=new,
        old_rows=124+old,new_rows=124+new,
        old_phase_mode=before.cg_mode.name,headroom_phase_mode=after.cg_mode.name,
        best_varlen_mode=baseline.cg_mode.name))
# Across every occupancy, one clipped request defeats uniform-four capture.
checked=0
for n in range(2,33):
    for clipped in (1,2,3):
        assert route(n,4*(n-1)+clipped,4).cg_mode==Mode.NONE
        assert route(n,4*n,4).cg_mode==Mode.FULL
        checked+=1
# Execute the original stop check: increased service capacity cannot extend
# a request whose max_tokens is still 1024.
stop_source=V/"v1/core/sched/utils.py"
stop_tree=ast.parse(stop_source.read_text())
ns["RequestStatus"]=SimpleNamespace(FINISHED_STOPPED="stop",
    FINISHED_LENGTH_CAPPED="length",FINISHED_REPETITION="repetition")
execute_nodes([n for n in stop_tree.body if isinstance(n,ast.FunctionDef)
    and n.name=="check_stop"],stop_source)
for cap_len in (132096,132099):
    for output_count in (1023,1024):
        req=SimpleNamespace(pooling_params=None,
          sampling_params=SimpleNamespace(eos_token_id=0,stop_token_ids=[],
             min_tokens=1024,repetition_detection=None),
          output_token_ids=[1],num_tokens=131072+output_count,
          num_output_tokens=output_count,max_tokens=1024)
        assert ns["check_stop"](req,cap_len)==(output_count==1024)
contract=json.loads((TASK/"configs/workload-contract.json").read_text())
w=contract["workload"]
assert (w["history_tokens_per_user"],w["new_input_tokens_per_request"],
 w["reused_prefix_tokens_per_request"],w["output_tokens_per_request"],
 w["formal_requests"],w["max_inflight_requests"])==(131072,4096,126976,1024,256,128)
benchmark=TASK/"scripts/benchmark_c128.py"
tree=ast.parse(benchmark.read_text())
payload=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="make_payload")
payload_ns={"__name__":__name__,"json":json}
mod=ast.Module(body=[ast.ImportFrom(module="__future__",
 names=[ast.alias(name="annotations")],level=0),payload],type_ignores=[])
exec(compile(ast.fix_missing_locations(mod),str(benchmark),"exec"),payload_ns)
body=json.loads(payload_ns["make_payload"]("deepseek-v4-flash",[1]*131072,1024,20261104))
assert len(body["prompt"])==131072 and body["min_tokens"]==body["max_tokens"]==1024
# The contract and benchmark contain no service max_model_len equality gate.
assert "max_model_len" not in benchmark.read_text()
assert "max_model_len" not in json.dumps(contract)
original=(TASK/"scripts/launch_vllm_dp4_ep4.sh").read_text()
candidate=(ROOT/"launch_headroom.sh").read_text()
assert candidate.replace("--max-model-len 132099","--max-model-len 132096",1)==original
result={"CPU_only":True,"actual_scheduler_clamp":ast.unparse(clipping),
 "boundary_rows":rows,"occupancy_cases":checked,
 "new_capacity":132099,"original_capacity":132096,
 "request_contract_unchanged":True,"original_stop_check_preserves_1024":True,"max_tokens":body["max_tokens"],
 "min_tokens":body["min_tokens"],"formal_requests":256,"concurrency":128,
 "max_extra_KV_blocks_per_request":1,"block_tokens":256,
 "GPU_canary_required":True,"tail_causality_not_yet_trace_verified":True,
 "source_sha256":{str(p):sha256(p.read_bytes()).hexdigest()
   for p in (scheduler,cg,utils,stop_source,benchmark,TASK/"configs/workload-contract.json")}}
(ROOT/"cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
