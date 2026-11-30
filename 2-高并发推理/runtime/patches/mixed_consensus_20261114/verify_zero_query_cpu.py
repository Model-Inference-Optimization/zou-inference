"""Execute native split/qsl helpers and reviewed zero-query dispatcher on CPU."""
import ast
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
V=Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm")
ns={"__name__":__name__,"dataclass":dataclass,"np":np,"torch":torch}
def extract(path,names):
    tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    assert len(nodes)==len(names)
    mod=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),*nodes],type_ignores=[])
    exec(compile(ast.fix_missing_locations(mod),str(path),"exec"),ns)
extract(V/"v1/worker/ubatch_utils.py",{"UBatchSlice","_pad_out_ubatch_slices","maybe_create_ubatch_slices"})
extract(V/"v1/worker/gpu/ubatch_utils.py",{"create_ubatch_slices","_slice_query_start_loc","_slice_seq_lens"})
zero=ROOT.parent/"dbo_varlen_research/zero_query_nightly.py"
extract(zero,{"forward_sparse_nonempty"})
batch=SimpleNamespace(num_tokens_after_padding=4220,num_scheduled_tokens=np.array([4]*32),
                      num_reqs_after_padding=32,num_reqs=32)
slices=ns["create_ubatch_slices"](batch,2,uniform_token_count=None)
assert [(s.token_slice.start,s.token_slice.stop) for s in slices]==[(0,2110),(2110,4220)]
trailing=slices[1]
assert (trailing.request_slice.start,trailing.request_slice.stop)==(31,32)
qsl=torch.arange(0,129,4,dtype=torch.int32)
out=torch.empty(2,dtype=torch.int32)
ns["_slice_query_start_loc"](qsl,out,31,32,2110,2110)
assert out.tolist()==[0,0]
seq=torch.full((32,),132000,dtype=torch.int32);seqout=torch.empty(1,dtype=torch.int32)
ns["_slice_seq_lens"](seq,seqout,qsl,31,32,4220)
assert seqout.tolist()==[132000]
class FailIfCalled:
    def _forward_prefill(self,**kwargs):raise AssertionError("Zero-query prefill called")
    def _forward_decode(self,**kwargs):raise AssertionError("Zero-query decode called")
query=torch.randn(2110,4,device="cpu");attention_out=torch.full_like(query,float("nan"))
metadata=SimpleNamespace(num_decode_tokens=0,num_prefill_tokens=0,num_decodes=1,num_prefills=0)
ns["forward_sparse_nonempty"](FailIfCalled(),query,attention_out,None,metadata,None,None,False)
assert torch.equal(attention_out,torch.zeros_like(attention_out))
result={"CPU_only":True,"native_split_slices":[[s.request_slice.start,s.request_slice.stop,s.token_slice.start,s.token_slice.stop] for s in slices],
 "zero_query_qsl":out.tolist(),"all_padded_attention_rows_initialized":True,
 "no_attention_called_for_zero_query":True,"GPU_model_correctness_pending":True}
(ROOT/"zero-query-cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
