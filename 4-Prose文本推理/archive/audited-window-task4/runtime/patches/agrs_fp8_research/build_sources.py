"""Generate independently named B12X prequantized W4A8 frontend; no GPU imports."""
from pathlib import Path
import ast, hashlib, json
OUT=Path(__file__).resolve().parent
BASE=OUT.parent / "b12x_research/fusion_research"
PKG=OUT.parent.parent / "venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/b12x"
def replace(s, before, after, n=1):
    assert s.count(before)==n, (before[:100],s.count(before),n)
    return s.replace(before,after)
def extract(s,name):
    node=next(n for n in ast.parse(s).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
    return "".join(s.splitlines(True)[min([node.lineno]+[d.lineno for d in node.decorator_list])-1:node.end_lineno])
def build():
    source={str(p):p.read_text() for p in (BASE/"task3_dynamic_mapped.py",BASE/"task3_silu_mapped.py",BASE/"task3_fusion_impl.py",PKG/"moe/fused_moe/_impl.py",PKG/"_lib/intrinsics.py")}
    hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in source.items()}
    pin=OUT/"upstream-sha256.json"
    if pin.exists():assert json.loads(pin.read_text())==hashes,"Pinned source drift"
    else:pin.write_text(json.dumps(hashes,indent=2)+"\n")
    dynamic=source[str(BASE/"task3_dynamic_mapped.py")]
    helper="""
@cute.jit
def _task3_load_prequant_k32(a: cute.Tensor, scales: cute.Tensor, token: Int32, block: Int32):
    payload = cute.make_rmem_tensor((8,), Uint32)
    for word in cutlass.range_constexpr(8):
        packed = Uint32(0)
        for byte in cutlass.range_constexpr(4):
            packed = packed | (Uint32(a[token, block * Int32(32) + Int32(word * 4 + byte)]) << Uint32(byte * 8))
        payload[word] = packed
    return payload, Uint32(scales[token, block])


"""
    dynamic=replace(dynamic,"class MoEDynamicKernelBackend:",helper+"class MoEDynamicKernelBackend:")
    # Replace precisely the four FC1 input quantization regions, leaving FC2 intact.
    lines=dynamic.splitlines(True); edits=[]
    for node in ast.walk(ast.parse(dynamic)):
        if isinstance(node,ast.If) and 3300<node.lineno<4300 and ast.unparse(node.test) == "cutlass.const_expr(self.w4a8_trellis)":
            start=node.lineno-2
            while start>=0 and not ("values, " in lines[start] and "_load_bf16x32_to_f32" in lines[start] or "values = cute.make_rmem_tensor(" in lines[start]):start-=1
            assert start>=0
            indent=lines[start][:len(lines[start])-len(lines[start].lstrip())]
            m1="m1_values" in lines[start]
            target="m1_payload, m1_mx_scale_byte" if m1 else "payload, mx_scale_byte"
            args="Int32(0), m1_blk_idx" if m1 else "token_idx, blk_idx"
            edits.append((start,node.end_lineno,indent+target+" = _task3_load_prequant_k32(a_input, task3_input_scales, "+args+")\n"))
    assert len(edits)==4,len(edits)
    for start,end,text in sorted(edits,reverse=True):lines[start:end]=[text]
    dynamic="".join(lines)
    dynamic=replace(dynamic,"        a_input: cute.Tensor,  # [num_tokens, K] bf16\n","        a_input: cute.Tensor,  # [num_tokens, K] E4M3 payload bytes\n        task3_input_scales: cute.Tensor,\n")
    dynamic=replace(dynamic,"        a_input: cute.Tensor,\n        topk_ids:","        a_input: cute.Tensor,\n        task3_input_scales: cute.Tensor,\n        topk_ids:")
    dynamic=replace(dynamic,"            a_input,\n            topk_ids,","            a_input,\n            task3_input_scales,\n            topk_ids,")
    silu=source[str(BASE/"task3_silu_mapped.py")].replace("from task3_dynamic_mapped import (","from task3_fp8_dynamic import (")
    impl=source[str(BASE/"task3_fusion_impl.py")].replace("from task3_silu_mapped import ","from task3_fp8_silu import ")
    impl=impl.replace("integration.task3_fused_expert_map.dynamic","integration.task3_agrs_prequant_fp8.dynamic").replace("task3_b12x::tp_moe_dynamic_mapped_launch","task3_agrs_fp8::dynamic_launch").replace("torch.ops.task3_b12x.tp_moe_dynamic_mapped_launch","torch.ops.task3_agrs_fp8.dynamic_launch")
    impl=replace(impl,"        a_ptr: cute.Pointer,\n","        a_ptr: cute.Pointer,\n        task3_input_scales_ptr: cute.Pointer,\n",2)
    impl=replace(impl,"        topk_ids = cute.make_tensor(\n","        task3_input_scales = cute.make_tensor(task3_input_scales_ptr, layout=cute.make_layout((num_tokens, self._k // 32), stride=(self._k // 32, 1)))\n        topk_ids = cute.make_tensor(\n",2)
    impl=replace(impl,"            a_input,\n            topk_ids,","            a_input,\n            task3_input_scales,\n            topk_ids,",2)
    impl=replace(impl,"    a_dtype = cutlass.BFloat16\n","    a_dtype = cutlass.Uint8\n")
    impl=replace(impl,"    scatter_fake = make_ptr(a_dtype, 16, cute.AddressSpace.gmem, assumed_align=16)","    scatter_fake = make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)")
    impl=replace(impl,"        a_input_fake,\n","        a_input_fake,\n        make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),\n")
    impl=replace(impl,"    a: torch.Tensor,\n","    a: torch.Tensor,\n    task3_input_scales: torch.Tensor,\n",4)
    impl=replace(impl,"        _gptr(cutlass.BFloat16, a),\n","        _gptr(cutlass.Uint8, a),\n        _gptr(cutlass.Uint8, task3_input_scales),\n")
    impl=replace(impl,"        a=a,\n","        a=a,\n        task3_input_scales=task3_input_scales,\n")
    impl=replace(impl,"        a,\n        flat_ids,","        a,\n        task3_input_scales,\n        flat_ids,")
    # PyTorch custom-op schemas are limited to 64 args in the pinned build.
    # M is exactly payload.shape[0], so do not transport it redundantly.
    for op_name in ("_tp_moe_dynamic_launch_op", "_tp_moe_dynamic_launch_fake"):
        previous=extract(impl,op_name)
        updated=replace(previous,"    m: int,\n", "")
        if op_name.endswith("_op"):
            updated=replace(updated,"        m=m,\n", "        m=int(a.shape[0]),\n")
        impl=replace(impl,previous,updated)
    previous=extract(impl,"_launch_dynamic")
    updated=replace(previous,"        E,\n        m,\n        k,", "        E,\n        k,")
    impl=replace(impl,previous,updated)
    guard="""    if a.dtype != torch.uint8 or a.shape != (m, k) or not a.is_contiguous():
        raise ValueError("Prequant payload must be contiguous uint8[M,K]")
    if task3_input_scales.dtype != torch.uint8 or task3_input_scales.shape != (m, k//32) or not task3_input_scales.is_contiguous() or task3_input_scales.device != a.device:
        raise ValueError("Prequant scales must be contiguous uint8[M,K/32]")
    if k % 32 or quant_mode != "w4a8_mx" or activation != "silu":
        raise ValueError("Only plain W4A8-MX SiLU is supported")
"""
    impl=replace(impl,"    if task3_expert_map.ndim != 1",guard+"    if task3_expert_map.ndim != 1")
    native_run=extract(source[str(PKG/"moe/fused_moe/_impl.py")],"b12x_moe_fp4")
    native_run=replace(native_run,"def b12x_moe_fp4(*, binding: TPMoEFP4Binding)","def run_prequant(*, binding: TPMoEFP4Binding, task3_input_scales: torch.Tensor, task3_expert_map: torch.Tensor)")
    native_run=replace(native_run,"    a = binding.a\n", "    if binding.implementation != \"dynamic\" or binding.quant_mode != \"w4a8_mx\" or binding.experts.activation != \"silu\":\n        raise ValueError(\"Prequant requires dynamic plain W4A8-MX SiLU; no micro fallback\")\n    a = binding.a\n")
    # Binding was made using the BF16 output as metadata carrier. Byte a is only
    # read by the new frontend; output/weight-plan I/O dtype remains BF16.
    native_run=native_run.replace("a.dtype","torch.bfloat16")
    native_run=native_run.replace("            a=a,\n            flat_ids=flat_ids,", "            a=a,\n            task3_input_scales=task3_input_scales,\n            task3_expert_map=task3_expert_map,\n            flat_ids=flat_ids,", 1)
    impl += "\n\n"+native_run+"\n"
    outputs={"task3_fp8_dynamic.py":dynamic,"task3_fp8_silu.py":silu,"task3_fp8_impl.py":impl}
    for n,t in outputs.items():ast.parse(t);(OUT/n).write_text(t)
    report={"status":"source_generated_not_gpu_compiled","fc1_quant_regions_replaced":len(edits),"input_layout":"uint8[M,K] E4M3 + uint8[M,K/32] UE8M0","fc2":"unchanged native intrinsic","upstream_sha256":hashes,"output_sha256":{n:hashlib.sha256(t.encode()).hexdigest() for n,t in outputs.items()}}
    (OUT/"generation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))
if __name__=="__main__":build()
