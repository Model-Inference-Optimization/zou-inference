"""Pin and clone the active packet consumer; never patch installed sources."""
from pathlib import Path
import ast, hashlib, json
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/"packed_fp8_transport_research/fused"
def replace_once(text,old,new):
    if text.count(old)!=1:raise RuntimeError((old[:120],text.count(old)))
    return text.replace(old,new)
def build():
    names=("packet_dynamic.py","packet_silu.py","packet_impl.py")
    sources={name:(BASE/name).read_text() for name in names}
    pins={str(BASE/name):hashlib.sha256(text.encode()).hexdigest()
          for name,text in sources.items()}
    previous=ROOT/"source-pins.json"
    if previous.exists() and json.loads(previous.read_text())!=pins:
        raise RuntimeError("Active packet consumer source drift")
    previous.write_text(json.dumps(pins,indent=2)+"\n")
    dynamic=sources["packet_dynamic.py"]
    dynamic=replace_once(dynamic,"_SF_VEC_SIZE = 16",
        "from .register_quant import quantize_registers_to_shared\n\n_SF_VEC_SIZE = 16")
    anchor="        self.mma_register_requirement = 232"
    dynamic=replace_once(dynamic,anchor,anchor+"""
        # This source candidate changes only the exact plain fused M16 path.
        self.task3_register_quant = bool(
            quant_recipe == "w4a8_mx" and w4a8_repacked
            and mma_tiler_mn == (16, 128) and activation == "silu"
            and num_topk == 6 and not materialize_intermediate
            and not direct_routing and not deterministic_output
            and not w4a8_n64_repacked and not w4a8_n64_tail
            and not swap_ab and not separate_w13_halves
        )
""")
    anchor="""                                    n_in_arr[_nt] = n_in
                                    if cutlass.const_expr(self.w4a8_trellis):"""
    dynamic=replace_once(dynamic,anchor,"""                                    if cutlass.const_expr(self.task3_register_quant):
                                        # FC1 ownership only: one contiguous N32 block
                                        # per warp enables an exact warp-local K32 max.
                                        n_in = warp_idx * Int32(32) + Int32(_nt * 8) + lane_g
                                    n_in_arr[_nt] = n_in
                                    if cutlass.const_expr(self.w4a8_trellis):""")
    begin=dynamic.index("                        # Activation into sC (same math as the nvfp4 path), then")
    stop=dynamic.index("                        if cutlass.const_expr(self.materialize_intermediate):",begin)
    tail="""                        cute.arch.fence_proxy("async.shared", space="cta")
                        self.epilog_sync_barrier.arrive_and_wait()
"""
    body=dynamic[begin:stop]
    if not body.endswith(tail):raise RuntimeError("Epilogue boundary changed")
    body=body[:-len(tail)]
    direct="""                        if cutlass.const_expr(self.task3_register_quant):
                            rq_values = cute.make_rmem_tensor((2, 8), cutlass.Float32)
                            rq_values.fill(0.0)
                            for rq_half in cutlass.range_constexpr(2):
                                rq_row = lane_g + Int32(rq_half * 8)
                                for rq_nt in cutlass.range_constexpr(4):
                                    rq_g = gate_acc[(None, 0, rq_nt)]
                                    rq_u = up_acc[(None, 0, rq_nt)]
                                    for rq_j in cutlass.range_constexpr(2):
                                        if rq_row < valid_rows:
                                            rq_value = self._gated_activation_value(
                                                alpha_value * rq_g[rq_half * 2 + rq_j],
                                                alpha_value * rq_u[rq_half * 2 + rq_j],
                                            )
                                            # Preserve the exact old BF16 rounding boundary.
                                            rq_values[rq_half, rq_nt * 2 + rq_j] = (
                                                rq_value.to(cutlass.BFloat16).to(cutlass.Float32)
                                            )
                            quantize_registers_to_shared(rq_values, Int32(tidx),
                                valid_rows, sa_flat_addr, sfa_base_addr)
                        else:
"""
    dynamic=dynamic[:begin]+direct+"".join("    "+line if line.strip() else line for line in body.splitlines(True))+tail+dynamic[stop:]
    silu=sources["packet_silu.py"]
    impl=sources["packet_impl.py"]
    impl=impl.replace("integration.task3_agrs_packet_strided.dynamic","integration.task3_regquant_packet_v1.dynamic")
    impl=impl.replace("task3_agrs_packet::dynamic_launch","task3_regquant_packet_v1::dynamic_launch")
    impl=impl.replace("torch.ops.task3_agrs_packet.dynamic_launch","torch.ops.task3_regquant_packet_v1.dynamic_launch")
    impl=replace_once(impl,'        "packet-strided-v1",','        "packet-regquant-v1",')
    impl=replace_once(impl,"from .packet_layout import PacketLayout, validate_views",
        "from packed_fp8_transport_research.fused.packet_layout import PacketLayout, validate_views")
    impl=replace_once(impl,"    kernel = Task3MappedSilu(**kernel_kwargs)",
        "    kernel = Task3MappedSilu(**kernel_kwargs)\n    if not kernel.task3_register_quant:\n        raise ValueError(\"Register-quant gate resolved to an ineligible kernel\")")
    outputs={"packet_dynamic.py":dynamic,"packet_silu.py":silu,"packet_impl.py":impl}
    for name,text in outputs.items():
        ast.parse(text);(ROOT/name).write_text(text)
    report={"candidate":"fused packet M16 FC1 warp-contiguous register quantization",
        "status":"CPU_source_only_GPU_gate_pending","active_source_modified":False,
        "supported_global_M":[384,512],
        "source_sha256":pins,"output_sha256":{
            name:hashlib.sha256(text.encode()).hexdigest() for name,text in outputs.items()},
        "changes":["FC1 N8 fragment ownership becomes contiguous N32 per warp",
            "BF16-rounded activation stays in registers",
            "quad max and native UE8M0/E4M3 replace BF16 shared roundtrip",
            "FC2, source packet, routing, atomics, weights and grid policy unchanged",
            "independent torch custom-op and compiler cache namespaces"]}
    (ROOT/"generation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":build()
