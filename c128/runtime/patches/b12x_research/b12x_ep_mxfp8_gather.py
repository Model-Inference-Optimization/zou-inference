"""Inactive optional variant: MXFP8 AgRs transport, BF16 reconstruction for B12x.

Requires the base EP adapter's GPU qualification first. This variant is not enabled
by importing or setting the base EP flag; call install() with the extra opt-in.
"""
from __future__ import annotations
import os
import torch
import triton
import triton.language as tl

from b12x_ep_adapter import Task3B12xEPExperts, _align16, _vllm_b12x


@triton.jit
def _dequant_rows(
    values, scales, output, count,
    K: tl.constexpr, V0: tl.constexpr, V1: tl.constexpr,
    S0: tl.constexpr, S1: tl.constexpr, BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0,BLOCK)
    row, col = i // K, i % K
    q = tl.load(values + row*V0 + col*V1, mask=i<count, other=0).to(tl.float32)
    s = tl.load(scales + row*S0 + (col//32)*S1, mask=i<count, other=0).to(tl.float32)
    factor = tl.exp2(s - 127.0)
    value = tl.where(s == 255, float("nan"), q * factor)
    tl.store(output+i,value,mask=i<count)


def dequant_into(values, scales, output):
    if values.dtype != torch.float8_e4m3fn:
        raise TypeError("MXFP8 transport requires E4M3 values")
    if scales is None or scales.dtype != torch.uint8:
        raise TypeError("MXFP8 transport requires uint8 E8M0 scales")
    m,k=map(int,values.shape)
    if scales.shape != (m,k//32) or k%32:
        raise ValueError("Requires unswizzled row-major [M,K/32] MXFP8 scales")
    if output.dtype != torch.bfloat16 or output.shape != values.shape or not output.is_contiguous():
        raise ValueError("BF16 dequant output shape/layout mismatch")
    if m:
        _dequant_rows[(triton.cdiv(m*k,1024),)](
            values,scales,output,m*k,k,*values.stride(),*scales.stride(),1024,
        )


class Task3B12xEPMxfp8GatherExperts(Task3B12xEPExperts):
    @staticmethod
    def _supports_parallel_config(parallel):
        return parallel.use_ep and Task3B12xEPExperts._supports_parallel_config(parallel)

    @property
    def expects_unquantized_inputs(self):
        # Decide from the SAME DP chunk sizes used by AgRs, never local M:
        # otherwise uneven DP ranks could call collectives with different dtypes.
        # Preserve B12x's unquantized tiny path and avoid extra launch latency.
        from vllm.forward_context import get_forward_context
        metadata = get_forward_context().dp_metadata
        if metadata is None:
            return True
        sizes = metadata.get_chunk_sizes_across_dp_rank()
        if sizes is None:
            return True
        minimum = int(os.environ.get("TASK3_B12X_MXFP8_MIN_GLOBAL_TOKENS", "32"))
        if minimum < 1:
            raise ValueError("MXFP8 global-token threshold must be positive")
        return sum(sizes) < minimum

    def workspace_shapes(self,M,N,K,topk,global_num_experts,
                         local_num_experts,expert_tokens_meta,activation):
        first,second,out = super().workspace_shapes(
            M,N,K,topk,global_num_experts,local_num_experts,expert_tokens_meta,activation,
        )
        size = _align16(second[0]*self.moe_config.in_dtype.itemsize)
        size += M*K*torch.bfloat16.itemsize
        return first,(size//self.moe_config.in_dtype.itemsize,),out

    def apply(self,output,hidden_states,w1,w2,topk_weights,topk_ids,
              activation,global_num_experts,expert_map,a1q_scale,a2_scale,
              workspace13,workspace2,expert_tokens_meta,apply_router_weight_on_input):
        if hidden_states.dtype == torch.bfloat16:
            if a1q_scale is not None:
                raise ValueError("Unquantized B12x input unexpectedly carries scales")
            return super().apply(
                output,hidden_states,w1,w2,topk_weights,topk_ids,activation,
                global_num_experts,expert_map,None,a2_scale,workspace13,workspace2,
                expert_tokens_meta,apply_router_weight_on_input,
            )
        if workspace2 is None:
            raise RuntimeError("MXFP8 transport requires caller-owned workspace")
        m,k=map(int,hidden_states.shape)
        # The parent reserves kernel scratch + remapped ID/weight buffers.
        _,parent_shape,_ = Task3B12xEPExperts.workspace_shapes(
            self,m,self._prepared().intermediate_size*2,k,topk_ids.shape[1],
            global_num_experts,self._prepared().num_experts,expert_tokens_meta,activation,
        )
        offset = _align16(parent_shape[0]*self.moe_config.in_dtype.itemsize)
        raw=workspace2.view(-1).view(torch.uint8)
        nbytes=m*k*torch.bfloat16.itemsize
        if raw.numel()<offset+nbytes:
            raise ValueError("MXFP8 gather reconstruction scratch is insufficient")
        bf16=raw[offset:offset+nbytes].view(torch.bfloat16).view(m,k)
        dequant_into(hidden_states,a1q_scale,bf16)
        return super().apply(
            output,bf16,w1,w2,topk_weights,topk_ids,activation,global_num_experts,
            expert_map,None,a2_scale,workspace13,raw[:offset],
            expert_tokens_meta,apply_router_weight_on_input,
        )


def install():
    if os.environ.get("TASK3_ENABLE_B12X_EP_RESEARCH")!="1" or os.environ.get("TASK3_ENABLE_B12X_MXFP8_GATHER")!="1":
        raise RuntimeError("Both explicit B12x EP and MXFP8 gather opt-ins are required")
    _vllm_b12x.B12xExperts=Task3B12xEPMxfp8GatherExperts
