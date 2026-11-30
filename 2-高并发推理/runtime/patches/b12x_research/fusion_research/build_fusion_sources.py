"""Generate isolated B12X CUDA-DSL route-map fusion sources from pinned 1.5.1.

Never writes the installed package. Generated modules use a separate custom-op
and compile-cache namespace. Running this builder does not import torch.
"""
from pathlib import Path
import ast
import hashlib
import json
import re

PACKAGE = Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/b12x")
OUT = Path(__file__).resolve().parent
MODULES = ("moe/_shared/kernels/dynamic.py", "moe/_shared/kernels/silu.py", "moe/fused_moe/_impl.py")
def replace(text, before, after, count=1):
    observed=text.count(before)
    if observed != count:
        raise RuntimeError(f"Expected {count} edit anchors, got {observed}: {before[:70]!r}")
    return text.replace(before,after)
def extract(source,names):
    tree=ast.parse(source)
    lines=source.splitlines(keepends=True)
    found={}
    for n in tree.body:
        if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names:
            start=min([n.lineno]+[d.lineno for d in n.decorator_list])
            found[n.name]="".join(lines[start-1:n.end_lineno])
    assert set(found)==set(names),set(names)-set(found)
    return found

def build():
    originals={name:(PACKAGE/name).read_text() for name in MODULES}
    hashes={name:hashlib.sha256(s.encode()).hexdigest() for name,s in originals.items()}
    pin=OUT/"upstream-sha256.json"
    if pin.exists() and json.loads(pin.read_text()) != hashes:
        raise RuntimeError("Pinned B12X source drift; rebase required")
    if not pin.exists():pin.write_text(json.dumps(hashes,indent=2)+"\n")
    dynamic=originals[MODULES[0]]
    helper = """@cute.jit
def _task3_mapped_route_id(topk_ids: cute.Tensor, slot: Int32, expert_map: cute.Tensor):
    # A zero-length map preserves the original local-ID reference path.
    gid = topk_ids[slot].to(cutlass.Int64)
    result = Int32(-1)
    if Int32(expert_map.shape[0]) == Int32(0):
        result = gid.to(Int32)
    else:
        if gid >= cutlass.Int64(0) and gid < cutlass.Int64(expert_map.shape[0]):
            result = expert_map[gid].to(Int32)
    return result


"""
    dynamic=replace(dynamic,"class MoEDynamicKernelBackend:",helper+"class MoEDynamicKernelBackend:")
    dynamic=replace(dynamic,"        topk_ids: cute.Tensor,  # [num_tokens * topk] int32\n",
                    "        topk_ids: cute.Tensor,  # global or local IDs\n        task3_expert_map: cute.Tensor,\n")
    dynamic=replace(dynamic,"        topk_ids: cute.Tensor,\n","        topk_ids: cute.Tensor,\n        task3_expert_map: cute.Tensor,\n")
    dynamic=replace(dynamic,"            topk_ids,\n            topk_weights,\n",
                    "            topk_ids,\n            task3_expert_map,\n            topk_weights,\n")
    pattern=r"topk_ids\[([A-Za-z_][A-Za-z_0-9]*)\]\.to\(Int32\)"
    reads=re.findall(pattern,dynamic)
    if len(reads)!=8:raise RuntimeError(("Expected all 8 native route reads",reads))
    dynamic=re.sub(pattern,r"_task3_mapped_route_id(topk_ids, \1, task3_expert_map)",dynamic)
    silu=replace(originals[MODULES[1]],"from b12x.moe._shared.kernels.dynamic import (","from task3_dynamic_mapped import (")
    names=("_DynamicMoELaunch","_DynamicMoEW6A8Launch","_DynamicMoEW4A8Launch",
           "_get_dynamic_kernel","_launch_dynamic_flat","_tp_moe_dynamic_launch_op",
           "_tp_moe_dynamic_launch_fake","_launch_dynamic")
    pieces=extract(originals[MODULES[2]],names)
    for name in ("_DynamicMoELaunch","_DynamicMoEW4A8Launch"):
        text=pieces[name]
        text=replace(text,"        topk_ids_ptr: cute.Pointer,\n",
                     "        topk_ids_ptr: cute.Pointer,\n        task3_expert_map_ptr: cute.Pointer,\n        task3_global_e: cutlass.Int32,\n")
        text=replace(text,"        topk_weights_t = cute.make_tensor(\n",
                     "        task3_expert_map = cute.make_tensor(task3_expert_map_ptr, layout=cute.make_layout((task3_global_e,), stride=(1,)))\n        topk_weights_t = cute.make_tensor(\n")
        text=replace(text,"            topk_ids,\n            topk_weights_t,\n",
                     "            topk_ids,\n            task3_expert_map,\n            topk_weights_t,\n")
        pieces[name]=text
    text=pieces["_get_dynamic_kernel"]
    text=replace(text,"    kernel = activation_spec.make_dynamic_kernel(**kernel_kwargs)\n",
                 '    if quant_mode != "w4a8_mx" or activation != "silu" or external_route_plan or deterministic_output:\n        raise ValueError("Fused EP map kernel requires atomic MXFP4 SiLU with internal routing")\n    kernel = Task3MappedSilu(**kernel_kwargs)\n')
    text=replace(text,"        topk_ids_fake,\n        topk_weights_fake,\n",
                 "        topk_ids_fake,\n        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),\n        cutlass.Int32(0),\n        topk_weights_fake,\n")
    text=replace(text,'"integration.tp_moe.dynamic",\n            9,','"integration.task3_fused_expert_map.dynamic",\n            1,')
    pieces["_get_dynamic_kernel"]=text
    for name in ("_launch_dynamic_flat","_tp_moe_dynamic_launch_op","_tp_moe_dynamic_launch_fake","_launch_dynamic"):
        text=pieces[name]
        text=replace(text,"    flat_ids: torch.Tensor,\n","    flat_ids: torch.Tensor,\n    task3_expert_map: torch.Tensor,\n")
        pieces[name]=text
    text=pieces["_launch_dynamic_flat"]
    text=replace(text,"        _gptr(ids_cutlass_dtype, flat_ids, ids_align),\n",
                 "        _gptr(ids_cutlass_dtype, flat_ids, ids_align),\n        _gptr(cutlass.Int32, task3_expert_map, 4),\n        int(task3_expert_map.numel()),\n")
    text=replace(text,"    quant_mode = _normalize_quant_mode(quant_mode)\n",
                 '    if task3_expert_map.ndim != 1 or task3_expert_map.dtype != torch.int32 or not task3_expert_map.is_contiguous() or task3_expert_map.device != a.device:\n        raise ValueError("Fused route map must be contiguous int32 on activation device")\n    if external_route_plan_requested or deterministic_output:\n        raise ValueError("Fused EP map excludes external route planner and deterministic output")\n    quant_mode = _normalize_quant_mode(quant_mode)\n')
    pieces["_launch_dynamic_flat"]=text
    text=pieces["_tp_moe_dynamic_launch_op"]
    text=replace(text,'"b12x::tp_moe_dynamic_launch"','"task3_b12x::tp_moe_dynamic_mapped_launch"')
    text=replace(text,"        flat_ids=flat_ids,\n","        flat_ids=flat_ids,\n        task3_expert_map=task3_expert_map,\n")
    text=replace(text,"    topk_ids_are_i32: bool,\n","")
    text=replace(text,"        topk_ids_are_i32=topk_ids_are_i32,\n","        topk_ids_are_i32=flat_ids.dtype == torch.int32,\n")
    pieces["_tp_moe_dynamic_launch_op"]=text
    pieces["_tp_moe_dynamic_launch_fake"]=replace(pieces["_tp_moe_dynamic_launch_fake"],"    topk_ids_are_i32: bool,\n","")
    text=pieces["_launch_dynamic"]
    text=replace(text,"torch.ops.b12x.tp_moe_dynamic_launch(","torch.ops.task3_b12x.tp_moe_dynamic_mapped_launch(")
    text=replace(text,"        flat_ids,\n        flat_weights,\n","        flat_ids,\n        task3_expert_map,\n        flat_weights,\n")
    text=replace(text,"        topk_ids_dtype == torch.int32,\n","")
    pieces["_launch_dynamic"]=text
    prelude="""# Generated by build_fusion_sources.py; separate process-local CUDA ABI.
from __future__ import annotations
from b12x.moe.fused_moe import _impl as _original_impl
for _key, _value in vars(_original_impl).items():
    if not (_key.startswith("__") and _key.endswith("__")):
        globals()[_key] = _value
from task3_silu_mapped import MoEDynamicKernelSilu as Task3MappedSilu
_DYNAMIC_KERNEL_CACHE = {}
register_program_cache(_DYNAMIC_KERNEL_CACHE)

"""
    impl=prelude+"\n\n".join(pieces[n] for n in names)+"\n"
    written={"task3_dynamic_mapped.py":dynamic,"task3_silu_mapped.py":silu,"task3_fusion_impl.py":impl}
    for name,text in written.items():
        ast.parse(text)
        (OUT/name).write_text(text)
    report={"status":"source_generated_not_gpu_compiled","route_reads_fused":reads,
            "upstream_sha256":hashes,"output_sha256":{n:hashlib.sha256(t.encode()).hexdigest() for n,t in written.items()}}
    (OUT/"generation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))
if __name__=="__main__":build()
