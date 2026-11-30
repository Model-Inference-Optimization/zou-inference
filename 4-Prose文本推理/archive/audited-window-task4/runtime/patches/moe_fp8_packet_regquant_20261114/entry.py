"""Exact-shape packet consumer; no service hook and no import-time CUDA."""
from pathlib import Path
from dataclasses import replace
import hashlib,json
SUPPORTED_M=(384,512)
def verify_sources():
    root=Path(__file__).resolve().parent
    data=json.loads((root/"generation.json").read_text())
    for path,expected in data["source_sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
            raise RuntimeError("Source drift: "+path)
    for name,expected in data["output_sha256"].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError("Candidate drift: "+name)
    for name,expected in data.get("auxiliary_sha256",{}).items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError("Auxiliary source drift: "+name)
    return data

def run_packet(*,plan,scratch,packet,hidden,topk,id_bytes,prepared,output,expert_map):
    import torch
    from b12x.moe import fused_moe
    from packed_fp8_transport_research.fused.packet_layout import PacketLayout,validate_views
    from .packet_impl import run_prequant
    if packet.shape[0] not in SUPPORTED_M:
        raise ValueError("Register-quant candidate admits global M384 and M512 only")
    if (hidden,topk,prepared.num_experts,prepared.hidden_size,prepared.intermediate_size)!=(4096,6,64,4096,2048):
        raise ValueError("Require H4096/I2048/top6/local E64")
    if expert_map.shape!=(256,) or expert_map.dtype!=torch.int32:
        raise ValueError("Global E256 int32 expert map required")
    layout=PacketLayout.make(hidden,topk,id_bytes)
    q,s,w,ids=layout.views(packet)
    validate_views(q,s,w,ids)
    if (plan.launch_plan.implementation!="dynamic"
        or plan.launch_plan.execution.tile_m!=16
        or output.dtype!=torch.bfloat16 or output.shape!=q.shape):
        raise ValueError("Require dynamic fused M16 and BF16 output")
    binding=fused_moe.bind(plan,scratch=scratch,a=output,experts=prepared,
        topk_weights=w,topk_ids=ids,output=output,input_scales_static=True)
    if (binding.quant_mode!="w4a8_mx" or binding.num_topk!=6
        or binding.topk_weights.data_ptr()!=w.data_ptr()
        or binding.topk_ids.data_ptr()!=ids.data_ptr()):
        raise ValueError("Native binding must preserve packet route aliases")
    return run_prequant(binding=replace(binding,a=q),task3_input_scales=s,task3_expert_map=expert_map)
