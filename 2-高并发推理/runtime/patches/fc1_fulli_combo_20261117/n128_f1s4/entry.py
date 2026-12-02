"""Pinned packet Full-I K128 entry; no service installation."""
from pathlib import Path
from dataclasses import replace
import hashlib,json
def verify_sources():
    from ..manifest import verify
    return verify()
def freeze_shared_input(prepared):
    import torch
    if torch.cuda.is_current_stream_capturing():raise RuntimeError("Prepare shared-input metadata before capture")
    if prepared.can_share_input(input_scales_static=True):return prepared
    if (prepared.source_format,prepared.num_experts,prepared.hidden_size,prepared.intermediate_size)!=("fp4_e8m0_k32",64,4096,2048):
        raise ValueError("Require official E64 H4096 I2048 weights")
    if not bool((prepared.a1_gscale==1).all().item()):raise ValueError("Immutable unit source scale required")
    return replace(prepared,a1_gscale=prepared.a1_gscale.reshape(-1)[:1])
def required_intermediate_bytes(binding):
    return int(binding.physical_tiles_capacity)*16*(2048+64)
def run_packet(*,plan,scratch,packet,hidden,topk,id_bytes,prepared,output,expert_map,intermediate,reference=False):
    import torch
    from b12x.moe import fused_moe
    from packed_fp8_transport_research.fused.packet_layout import PacketLayout,validate_views
    if reference:
        from .packet_impl import run_prequant
    else:
        from .packet_impl import run_prequant
    if (packet.shape[0] not in (128,160,256,320,384,512,640) or (hidden,topk,prepared.num_experts,prepared.intermediate_size)!=(4096,6,64,2048)):
        raise ValueError("M384/512 E64 H4096 I2048 top6 only")
    q,s,w,ids=PacketLayout.make(hidden,topk,id_bytes).views(packet);validate_views(q,s,w,ids)
    if not prepared.can_share_input(input_scales_static=True):raise ValueError("Freeze shared-input contract before capture")
    binding=fused_moe.bind(plan,scratch=scratch,a=output,experts=prepared,
        topk_weights=w,topk_ids=ids,output=output,input_scales_static=True)
    if (binding.implementation!="dynamic" or binding.quant_mode!="w4a8_mx"
        or binding.execution_plan.execution.tile_m!=16 or expert_map.shape!=(256,)
        or expert_map.dtype!=torch.int32):raise ValueError("M16 dynamic mapped MXFP4 required")
    needed=required_intermediate_bytes(binding)
    if (intermediate.dtype!=torch.uint8 or not intermediate.is_contiguous()
        or intermediate.numel()<needed or intermediate.data_ptr()%16
        or intermediate.device!=packet.device):raise ValueError("Caller-owned aligned full-I workspace required")
    return run_prequant(binding=replace(binding,a=q,materialized_intermediate=intermediate),
        task3_input_scales=s,task3_expert_map=expert_map)
