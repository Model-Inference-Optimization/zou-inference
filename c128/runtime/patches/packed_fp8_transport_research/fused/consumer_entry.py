"""Direct packet fields -> native binding -> generated strided CUDA frontend."""
from __future__ import annotations
from dataclasses import replace
from .packet_layout import PacketLayout,validate_views

def run_packet(*,plan,scratch,packet,hidden,topk,id_bytes,prepared,output,expert_map):
    import torch
    from b12x.moe import fused_moe
    from .packet_impl import run_prequant
    layout=PacketLayout.make(hidden,topk,id_bytes)
    payload,scales,weights,ids=layout.views(packet)
    validate_views(payload,scales,weights,ids)
    if plan.launch_plan.implementation!="dynamic" or output.dtype!=torch.bfloat16 or output.shape!=payload.shape:
        raise ValueError("Packet consumer requires dynamic W4A8 and matching BF16 output")
    # Native dynamic route planning computes total_pairs // M. A zero-row
    # packet is legal for an idle DP rank but must short-circuit before that
    # division; the caller still participates in the surrounding collective.
    if payload.shape[0] == 0:
        if output.numel() != 0:
            raise ValueError("Zero-row packet requires a zero-row output")
        return output
    # Binding retains live rank-2 route views. It does not flatten them.
    binding=fused_moe.bind(plan,scratch=scratch,a=output,experts=prepared,
                          topk_weights=weights,topk_ids=ids,output=output,input_scales_static=True)
    if binding.topk_weights.data_ptr()!=weights.data_ptr() or binding.topk_ids.data_ptr()!=ids.data_ptr():
        raise RuntimeError("Native binding unexpectedly copied packet route fields")
    return run_prequant(binding=replace(binding,a=payload),task3_input_scales=scales,task3_expert_map=expert_map)
