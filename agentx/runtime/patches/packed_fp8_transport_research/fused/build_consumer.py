"""Build independent packet-strided B12X CUDA consumer; no imports/GPUs."""
from __future__ import annotations
import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent.parent/"agrs_fp8_research"
def replace(s,a,b,n=1):
    if s.count(a)!=n:raise RuntimeError((a[:120],s.count(a),n))
    return s.replace(a,b)
def build():
    names=("task3_fp8_impl.py","task3_fp8_dynamic.py","task3_fp8_silu.py")
    sources={name:(BASE/name).read_text() for name in names}
    hashes={name:hashlib.sha256(s.encode()).hexdigest() for name,s in sources.items()}
    pinned=ROOT/"upstream-sha256.json"
    if pinned.exists():
        if json.loads(pinned.read_text())!=hashes:raise RuntimeError("FP8 consumer upstream changed")
    else:pinned.write_text(json.dumps(hashes,indent=2)+"\n")
    dynamic=sources["task3_fp8_dynamic.py"]
    dynamic=replace(dynamic,"gid = topk_ids[slot].to(cutlass.Int64)",
                    "gid = topk_ids[slot // Int32(topk_ids.shape[1]), slot % Int32(topk_ids.shape[1])].to(cutlass.Int64)")
    dynamic=replace(dynamic,"total_pairs = Int32(topk_ids.shape[0])",
                    "total_pairs = Int32(topk_ids.shape[0]) * Int32(topk_ids.shape[1])")
    dynamic=replace(dynamic,"topk_weights[flat_tid]","topk_weights[flat_tid // Int32(topk_weights.shape[1]), flat_tid % Int32(topk_weights.shape[1])]")
    dynamic=replace(dynamic,"topk_weights[pair_idx]","topk_weights[pair_idx // Int32(topk_weights.shape[1]), pair_idx % Int32(topk_weights.shape[1])]",2)
    # _task3_load_prequant_k32 already addresses [row,column]; preserve exact
    # payload construction and FC2 quantization, changing only source strides.
    silu=replace(sources["task3_fp8_silu.py"],"from task3_fp8_dynamic import (","from .packet_dynamic import (")
    impl=replace(sources["task3_fp8_impl.py"],"from task3_fp8_silu import ","from .packet_silu import ")
    impl=impl.replace("integration.task3_agrs_prequant_fp8.dynamic","integration.task3_agrs_packet_strided.dynamic")
    impl=impl.replace("task3_agrs_fp8::dynamic_launch","task3_agrs_packet::dynamic_launch")
    impl=impl.replace("torch.ops.task3_agrs_fp8.dynamic_launch","torch.ops.task3_agrs_packet.dynamic_launch")
    impl=replace(impl,"_DYNAMIC_KERNEL_CACHE = {}",
        "from .packet_layout import PacketLayout, validate_views\n_DYNAMIC_KERNEL_CACHE = {}")
    impl=replace(impl,"a_ptr, layout=cute.make_layout((num_tokens, self._k), stride=(self._k, 1))",
        "a_ptr, layout=cute.make_layout((num_tokens, self._k), stride=(self._task3_packet_row_bytes, 1))",2)
    impl=replace(impl,"stride=(self._k // 32, 1)))",
        "stride=(self._task3_packet_row_bytes, 1)))",2)
    impl=replace(impl,"layout=cute.make_layout((num_tokens * self._num_topk,), stride=(1,)),",
        "layout=cute.make_layout((num_tokens, self._num_topk), stride=(self._task3_ids_row_stride, 1)),",4)
    # Previous replacement catches IDs and weights together; weights are FP32.
    impl=replace(impl,"topk_weights_ptr,\n            layout=cute.make_layout((num_tokens, self._num_topk), stride=(self._task3_ids_row_stride, 1)),",
        "topk_weights_ptr,\n            layout=cute.make_layout((num_tokens, self._num_topk), stride=(self._task3_packet_row_bytes // 4, 1)),",2)
    impl=replace(impl,"    topk_ids_align = 4 if topk_ids_dtype == torch.int32 else 8",
        """    topk_ids_align = 4 if topk_ids_dtype == torch.int32 else 8
    packet_layout = PacketLayout.make(k, num_topk, topk_ids_align)
    launch._task3_packet_row_bytes = packet_layout.row_bytes
    launch._task3_ids_row_stride = packet_layout.row_bytes // topk_ids_align""")
    old="""    if a.dtype != torch.uint8 or a.shape != (m, k) or not a.is_contiguous():
        raise ValueError("Prequant payload must be contiguous uint8[M,K]")
    if task3_input_scales.dtype != torch.uint8 or task3_input_scales.shape != (m, k//32) or not task3_input_scales.is_contiguous() or task3_input_scales.device != a.device:
        raise ValueError("Prequant scales must be contiguous uint8[M,K/32]")
"""
    impl=replace(impl,old,"    if a.shape != (m, k) or flat_ids.shape != (m, num_topk):\n        raise ValueError(\"Packet view differs from planned M/K/topk\")\n    validate_views(a, task3_input_scales, flat_weights, flat_ids)\n")
    # The dynamic plain W4A8 guard excludes W4A16/micro routes. Keep the live
    # routing views rank-2; native flatten would allocate a contiguous copy.
    impl=replace(impl,"flat_ids = _flatten_routing_ids(topk_ids)","flat_ids = topk_ids",2)
    impl=replace(impl,"flat_weights = _flatten_routing_weights(topk_weights)","flat_weights = topk_weights",2)
    # H/topk/ID dtype are in the existing compile key. Add layout ABI identity.
    impl=replace(impl,'    cache_key = (\n        str(quant_mode),',
        '    cache_key = (\n        "packet-strided-v1",\n        str(quant_mode),')
    outputs={"packet_dynamic.py":dynamic,"packet_silu.py":silu,"packet_impl.py":impl}
    for name,text in outputs.items():
        ast.parse(text);(ROOT/name).write_text(text)
    report={"status":"source_generated_CPU_only","route_reads_changed":4,
            "payload_scale_CUTE_row_stride":"packet.row_bytes",
            "route_rank":2,"routing_flatten":"removed from allowed dynamic path",
            "input_copy_kernels":0,"source_sha256":hashes,
            "output_sha256":{name:hashlib.sha256(text.encode()).hexdigest() for name,text in outputs.items()}}
    (ROOT/"generation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))
if __name__=="__main__":build()
