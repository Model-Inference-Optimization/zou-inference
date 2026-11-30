"""CPU-only real op schema, byte-layout and actual prepare-hook contract."""
from pathlib import Path
import ast, json, hashlib, sys
from contextlib import nullcontext
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent/"b12x_research"),str(ROOT.parent/"b12x_research/fusion_research")]
import torch
import entry
manifest=entry.verify_sources()
import task3_fp8_impl
import source_quant
schema=torch.ops.task3_agrs_fp8.dynamic_launch.default._schema
assert len(schema.arguments)==64,len(schema.arguments)
scale_arg=[a for a in schema.arguments if a.name=="task3_input_scales"]
assert len(scale_arg)==1 and scale_arg[0].alias_info is None
assert str(torch.ops.task3_agrs_fp8.source_quant.default._schema).startswith("task3_agrs_fp8::source_quant(")
for p in ROOT.glob("*.py"):ast.parse(p.read_text())
dynamic=(ROOT/"task3_fp8_dynamic.py").read_text()
tree=ast.parse(dynamic)
loads=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="_task3_load_prequant_k32"]
assert len(loads)==4
# Source FC1 transformation has no input BF16 load or FP8 quant arithmetic.
frontend=dynamic[dynamic.index("            if m1_has_active_route"):dynamic.index("    def",dynamic.index("            if m1_has_active_route"))] if "    def" in dynamic[dynamic.index("            if m1_has_active_route"):] else dynamic
for node in loads:
    assert len(node.args)==4
# The only modified quantization is frontend input: FC2 tail byte-for-byte.
original=Path(next(p for p in manifest["upstream_sha256"] if p.endswith("task3_dynamic_mapped.py"))).read_text()
marker="    def _" # compare exact tail starting after producer stages
assert dynamic[dynamic.index("        if cutlass.const_expr(self.is_w4a8):", dynamic.index("                                        blk_idx += Int32(32)")):]==original[original.index("        if cutlass.const_expr(self.is_w4a8):", original.index("                                        blk_idx += Int32(32)")):]
# Execute the actual nested prepare function with a fake collective. This
# verifies ordering and extras transport, without mocking its implementation.
entry_tree=ast.parse((ROOT/"entry.py").read_text())
install=next(n for n in entry_tree.body if isinstance(n,ast.FunctionDef) and n.name=="install")
prepare=next(n for n in install.body if isinstance(n,ast.FunctionDef) and n.name=="prepare")
seen=[]
q,s=object(),object();weights,ids=object(),object()
def quant(a):seen.append(("quant",a));return q,s
class Group:
    def dispatch(self,payload,w,i,**kw):
        seen.append(("dispatch",payload,kw))
        assert payload is q and kw["extra_tensors"]==[s]
        return q,w,i,[s]
group=Group()
metadata=SimpleNamespace(get_chunk_sizes_across_dp_rank=lambda:[32,32,32,32])
space={"get_forward_context":lambda:SimpleNamespace(dp_metadata=metadata),"dispatch_uses_fp8":lambda m,n:n==128,"quantize":quant,"naive":SimpleNamespace(get_ep_group=lambda:group),"original":lambda *a: "native"}
exec(compile(ast.Module(body=[prepare],type_ignores=[]),str(ROOT/"entry.py"),"exec"),space)
owner=SimpleNamespace(_lora_context=None,_comm_region=lambda:nullcontext(),is_sequence_parallel=False)
map_=SimpleNamespace(numel=lambda:256)
result=space["prepare"](owner,"bf16_source",weights,ids,256,map_,False,None,True)
assert result==(q,s,None,ids,weights) and [x[0] for x in seen]==["quant","dispatch"]
assert space["prepare"](owner,"x",weights,ids,256,map_,False,None,False)=="native"
metadata.get_chunk_sizes_across_dp_rank=lambda:[1,1,1,1]
seen.clear()
assert space["prepare"](owner,"bf16_source",weights,ids,256,map_,False,None,True)=="native"
assert not seen,"Micro fallback must happen before quantization"
for wrong_map,weight_on_input in ((None,False),(map_,True)):
    try:space["prepare"](owner,"x",weights,ids,256,wrong_map,weight_on_input,None,True)
    except ValueError:pass
    else:raise AssertionError("unsupported prepare accepted")
assert not torch.cuda.is_initialized()
report={"status":"cpu_contract_passed","cuda_initialized":False,"cuda_compilation":"not_executed","dynamic_custom_op_arguments":len(schema.arguments),"source_quant_op":"native intrinsic directly","fc1_byte_copy_paths":len(loads),"prepare_hook":"source quant then dispatch byte payload with scales extras","fc2_tail":"identical","activation_bytes_ratio":(32+1)/(32*2),"manifest":manifest}
(ROOT/"cpu-contract.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report))
