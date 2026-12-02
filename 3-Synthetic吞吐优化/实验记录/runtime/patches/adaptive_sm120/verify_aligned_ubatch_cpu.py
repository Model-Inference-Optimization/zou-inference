# SPDX-License-Identifier: Apache-2.0
"""Storage/view contracts without torch, NumPy, vLLM imports or GPU activity."""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from hashlib import sha256
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import textwrap

import aligned_ubatch_inputs as overlay


class Tensor:
    allocations = 0
    def __init__(self, shape, dtype="int64", device="cuda:0", *, data=None, ptr=None, offset=0, stride=None):
        self.shape = (shape,) if isinstance(shape, int) else tuple(shape)
        self.ndim, self.dtype, self.device = len(self.shape), dtype, device
        count = 1
        for n in self.shape: count *= n
        if data is None:
            Tensor.allocations += 1
            data = [None] * count
            ptr = Tensor.allocations * 4096
        self.data, self.ptr, self.offset = data, ptr, offset
        if stride is None:
            step = 1; strides = []
            for n in reversed(self.shape): strides.append(step); step *= n
            stride = tuple(reversed(strides))
        self.strides = stride
    def stride(self): return self.strides
    def element_size(self): return 8
    def data_ptr(self): return self.ptr + self.offset * 8
    def __getitem__(self, item):
        keys = item if isinstance(item, tuple) else (item,)
        keys = (*keys, *([slice(None)] * (self.ndim - len(keys))))
        shape, strides, offset = [], [], self.offset
        for key, n, step in zip(keys, self.shape, self.strides, strict=True):
            if isinstance(key, int): offset += key * step
            else:
                a,b,c = key.indices(n); assert c == 1
                offset += a * step; shape.append(max(0,b-a)); strides.append(step)
        return Tensor(tuple(shape), self.dtype, self.device, data=self.data, ptr=self.ptr, offset=offset, stride=tuple(strides))
    def indices(self):
        return [self.offset + sum(i*s for i,s in zip(index,self.strides,strict=True))
                for index in itertools.product(*(range(n) for n in self.shape))]
    def values(self): return [self.data[i] for i in self.indices()]
    def copy_(self, source):
        assert self.shape == source.shape and self.dtype == source.dtype
        for dst, val in zip(self.indices(),source.values(),strict=True): self.data[dst] = val
        return self


@dataclass
class Batch:
    positions: Tensor
    is_padding: object = None


class Runner:
    pass


def extract_method(source, classname, name):
    tree = ast.parse(source)
    scope = tree.body if classname is None else next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==classname).body
    node = next(n for n in scope if isinstance(n,ast.FunctionDef) and n.name==name)
    return textwrap.dedent("\n".join(source.splitlines()[node.lineno-1:node.end_lineno]))


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--source",type=Path,required=True);args=parser.parse_args()
    source=args.source.read_text();assert sha256(source.encode()).hexdigest()==overlay.SOURCE_SHA256
    overlay._torch=SimpleNamespace(empty=lambda shape,**kw:Tensor(shape,**kw),int64="int64")
    runner=Runner();runner.num_ubatches=2;runner.device="cuda:0"
    runner.model_state=SimpleNamespace(rope_state=None)
    runner.kv_cache_config=SimpleNamespace(kv_cache_groups=[1,2,3])
    runner.vllm_config=SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v4")),
        parallel_config=SimpleNamespace(),scheduler_config=SimpleNamespace(max_num_batched_tokens=40),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=32))
    overlay.allocate_lane_buffers(runner)
    storage_ptrs=[t.data_ptr() for t in runner._task3_positions+runner._task3_slots]
    full=Tensor(40);full.data[:]=list(range(40));slots=Tensor((3,40));slots.data[:]=list(range(120))
    model_inputs={"positions":full,"input_ids":full,"inputs_embeds":None,"intermediate_tensors":None}
    ns={};exec("from __future__ import annotations\n"+extract_method(source,None,"slice_model_inputs"),ns)
    original_slice=ns["slice_model_inputs"]
    allocations=Tensor.allocations
    cases=[]
    for boundary in [1,3,5,7,8,15,17,20]:
        overlay.prepare_source(runner,Batch(full))
        for lane, sl in enumerate([slice(0,boundary),slice(boundary,40)]):
            original=full[sl];original_slots=slots[:,sl]
            staged=overlay.align_lane_input(runner,lane,Batch(original),sl)
            mapped=overlay.align_lane_slots(runner,lane,original_slots)
            assert staged.positions.data_ptr()%64==0
            assert staged.positions.values()==original.values()
            for group in range(3):
                assert mapped[group].data_ptr()%64==0
                assert mapped[group].values()==original_slots[group].values()
            inputs=overlay.slice_aligned_model_inputs(original_slice,model_inputs,sl)
            assert inputs["positions"] is staged.positions
            assert inputs["input_ids"].values()==original.values()
        cases.append({"lane1_start":boundary,"original_mod64":full[slice(boundary,40)].data_ptr()%64,
                      "staged_mod64":runner._task3_position_views[(boundary,40,None)].data_ptr()%64})
    assert Tensor.allocations==allocations,"per-step storage allocation occurred"
    assert storage_ptrs==[t.data_ptr() for t in runner._task3_positions+runner._task3_slots]
    full.data[:]=[v+1000 for v in full.data]
    overlay.prepare_source(runner,Batch(full));sl=slice(5,40)
    staged=overlay.align_lane_input(runner,1,Batch(full[sl]),sl)
    assert staged.positions.values()==full[sl].values(),"replay staging retained stale positions"
    assert full.data==list(range(1000,1040)),"source positions were changed"

    # Execute the transformed real prepare() body with metadata builders as spies.
    slices=[SimpleNamespace(token_slice=slice(0,5),request_slice=slice(0,1)),
            SimpleNamespace(token_slice=slice(5,40),request_slice=slice(1,2))]
    seen=[]
    def metadata(batch,mode,tables,mappings,*args,**kwargs):
        lane=kwargs["ubatch_idx"]
        assert batch.positions.data_ptr()%64==0
        assert all(mappings[g].data_ptr()%64==0 for g in range(3))
        seen.append(lane);return {"positions":batch.positions,"slots":mappings}
    runner.model_state.prepare_attn=metadata
    runner.ubatch_query_start_loc=[None,None];runner.ubatch_seq_lens=[None,None]
    runner.ubatch_dcp_local_seq_lens=[None,None];runner.dcp_size=1;runner.dcp_rank=0;runner.cp_interleave=1
    runner.attn_groups=[];runner._make_forward_contexts=lambda *args:args
    env={"CUDAGraphMode":SimpleNamespace(NONE="NONE"),"create_ubatch_slices":lambda *args:slices,
         "_slice_input_batch":lambda batch,sl,*a,**kw:Batch(batch.positions[sl.token_slice]),
         "_task3_alignment_prepare_source":overlay.prepare_source,
         "_task3_alignment_lane_input":overlay.align_lane_input,
         "_task3_alignment_lane_slots":overlay.align_lane_slots,
         "build_slot_mappings_by_layer":lambda *args:args,"UBatchState":SimpleNamespace}
    transformed=overlay.rewrite_prepare(extract_method(source,"UBatchRunner","prepare"))
    exec("from __future__ import annotations\n"+transformed,env)
    tables=(Tensor((2,3)),)
    env["prepare"](runner,Batch(full),tables,slots)
    assert seen==[0,1]
    assert Tensor.allocations==allocations+1,"prepare allocated positions or slots dynamically"
    print(json.dumps({"status":"PASS","alignment_cases":cases,"persistent_buffers":True,
                      "copies_per_step_per_lane":{"positions":1,"slot_mappings":1},
                      "model_and_metadata_share_positions":True,"updated_values_preserved":True,
                      "real_prepare_body_executed":True,"gpu_validation":"NOT_RUN"},indent=2))


if __name__=="__main__":main()
