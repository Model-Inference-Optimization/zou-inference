"""Run with task3 venv Python -I; CPU tensors only, no vLLM/model/GPU import."""
import ast
import importlib.util
import itertools
import json
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from types import SimpleNamespace
import torch

ROOT = Path(__file__).resolve().parent
def load(name):
    spec=importlib.util.spec_from_file_location(name, ROOT/(name+".py"))
    mod=importlib.util.module_from_spec(spec)
    import sys
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod
policy, overlay = load("policy"), load("overlay")

class Mode(IntEnum):
    NONE=0
    FULL=2
@dataclass
class Desc:
    cg_mode: Mode
    num_tokens: int
    num_reqs: int
    num_ubatches: int=1
    num_active_loras: int=0
@dataclass
class Sync:
    num_tokens_across_dp: object
    uniform_token_count: object
    max_query_len: object
    eager: bool
    num_reqs: int
    skip_drafts: bool=False
class Manager:
    def dispatch(self, reqs, tokens, uniform, **kw):
        # Real FULL_DECODE_ONLY catalogue cannot capture mixed prefill.
        mode=Mode.FULL if uniform and tokens<=128 else Mode.NONE
        return Desc(mode,tokens,reqs,kw.get("num_ubatches",1))

def run(counts, rank, expected, votes=None, uniform=None):
    uniform = uniform or [4 if n<=128 and n>0 else 0 for n in counts]
    votes = votes or [1]*4
    matrix = torch.zeros((7,4),dtype=torch.int32,device="cpu")
    matrix[0] = torch.tensor(counts)
    matrix[1] = torch.tensor([2 if u else 0 for u in uniform])
    matrix[2] = torch.tensor(uniform)
    matrix[3].fill_(-1)
    matrix[4] = torch.tensor(votes)
    matrix[5] = torch.tensor([32 if n else 0 for n in counts])
    class Group:
        def cpu_all_reduce_(self, tensor): tensor.copy_(matrix)
    ns=dict(torch=torch, CUDAGraphMode=Mode, BatchExecutionDescriptor=Desc,
            DPSyncState=Sync, should_skip_dp_coordination=lambda:False,
            get_dp_group=lambda:Group(), get_num_ubatches=lambda p:p.num_ubatches,
            _task3_mixed_dbo_decide=policy.decide)
    fn=overlay.compiled_sync(ns)
    cfg=SimpleNamespace(enable_fault_tolerance=False, use_ubatching=True,
                        num_ubatches=2,dbo_prefill_token_threshold=256)
    desc,sync=fn(Manager(),Desc(Mode(matrix[1,rank].item()),counts[rank],32),
        counts[rank],32,uniform[rank] or None,4,rank,parallel_config=cfg,
        allow_ubatching=bool(votes[rank]),uniform_decode=uniform[rank]==4)
    assert (desc.num_ubatches==2)==expected, (counts,rank,desc)
    if sync is not None:
        assert sync.num_tokens_across_dp.device.type=="cpu"
    if expected:
        assert desc.num_tokens==max(counts)
        assert sync.num_tokens_across_dp.tolist()==[max(counts)]*4
        assert sync.eager  # No fabricated mixed-prefill FULL graph.
    return desc,sync

cases=[
 ([128]*4,False),([4,8,64,128],False),([0]*4,False),
 ([4220,128,128,128],False),([4220,4220,128,128],False),
 ([4220,4220,4220,128],True),([8192]*4,True),
 ([8192,8192,8192,0],False),([8192,8192,8192,1],False),
 ([1024,1024,1024,256],True),([256,128,128,128],False)]
checked=0
for counts,expected in cases:
    for perm in set(itertools.permutations(counts)):
        for rank in range(4):
            run(perm,rank,expected)
            checked+=1
for rank in range(4):
    run([8192]*4,rank,False,votes=[1,1,0,1])
    run([128]*4,rank,False,uniform=[0,0,0,0]) # variable-length pure decode
# Source rewrite is limited to one predicate; split, zero-query handling,
# graph dispatch and the existing one CPU all-reduce remain byte-identical.
source=overlay.SOURCE.read_text()
assert overlay.transformed_source().replace(overlay.NEW,overlay.OLD,1)==source
result={"CPU_only":True,"all_rank_cases":checked+8,
        "source_pin_verified":True,"single_predicate_rewrite":True,
        "no_new_collectives":True,"GPU_qualified":False,
        "examples":[{"counts":c,**policy.decide(c,enabled=True,
           num_ubatches=2,threshold=256).__dict__} for c,_ in cases]}
(ROOT/"cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
