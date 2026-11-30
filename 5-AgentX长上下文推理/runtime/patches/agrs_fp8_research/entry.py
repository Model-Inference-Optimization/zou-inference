"""Opt-in process-local FP8 AgRs, byte frontend, and unchanged BF16 combine.

No installed source is changed. Install after the EP v2/model integration.
All dispatch consumers must use this expert class; mixed kernels are excluded.
"""
from __future__ import annotations
import os, hashlib, json
from pathlib import Path
from dataclasses import replace

def verify_sources():
    root=Path(__file__).resolve().parent
    manifest=json.loads((root/"generation.json").read_text())
    for name,expected in manifest["upstream_sha256"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:raise RuntimeError("Upstream drift: "+name)
    for name,expected in manifest["output_sha256"].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:raise RuntimeError("Generated drift: "+name)
    return manifest

def run_prequant(*,plan,scratch,payload,scales,prepared,topk_weights,topk_ids,output,expert_map):
    import torch
    from b12x.moe import fused_moe
    from task3_fp8_impl import run_prequant as execute
    if payload.dtype!=torch.uint8 or scales.dtype!=torch.uint8 or output.dtype!=torch.bfloat16:
        raise TypeError("FP8 bytes + UE8M0 bytes + BF16 output required")
    if payload.shape!=output.shape or scales.shape!=(payload.shape[0],payload.shape[1]//32):
        raise ValueError("Payload, scale, output shape mismatch")
    if plan.launch_plan.implementation!="dynamic":
        raise ValueError("Prequant frontend needs a dynamic execution plan")
    # Native bind builds only metadata and scratch views. The output provides
    # the planned BF16 I/O metadata; its values are never read as activations.
    binding=fused_moe.bind(plan,scratch=scratch,a=output,experts=prepared,
        topk_weights=topk_weights,topk_ids=topk_ids,output=output,input_scales_static=True)
    return execute(binding=replace(binding,a=payload),task3_input_scales=scales,task3_expert_map=expert_map)

_INSTALLED=False
_EXPERTS=None
_PLAN_GATES={}  # expert-map pointer -> exact global rows -> native implementation

def dispatch_uses_fp8(expert_map,global_rows):
    if expert_map is None:return False
    return _PLAN_GATES.get(int(expert_map.data_ptr()),{}).get(int(global_rows))=="dynamic"

def experts_class():
    global _EXPERTS
    if _EXPERTS is not None:return _EXPERTS
    import torch
    from b12x_ep_adapter_v2 import _vllm_b12x
    from task3_b12x_global_model_integration import Task3B12xEPFusedGlobalModelExperts, warmup_counts
    from source_quant import quantize,warmup
    from fusion_entry import route_map
    class PrequantExperts(Task3B12xEPFusedGlobalModelExperts):
        _task3_agrs_fp8=True
        def _plan(self,*,tokens,topk,activation,apply_router_weight_on_input=False):
            plan=super()._plan(tokens=tokens,topk=topk,activation=activation,apply_router_weight_on_input=apply_router_weight_on_input)
            if hasattr(self,"_task3_map_ptr"):
                _PLAN_GATES.setdefault(int(self._task3_map_ptr),{})[int(tokens)]=plan.launch_plan.implementation
            return plan
        def workspace_shapes(self,M,N,K,topk,global_num_experts,local_num_experts,expert_tokens_meta,activation):
            # Parent EP fallback can reserve route buffers for micro. This
            # candidate requires dynamic; scratch sizes remain native BF16.
            plan=self._plan(tokens=M,topk=topk,activation=activation,apply_router_weight_on_input=False)
            if plan.launch_plan.implementation!="dynamic":return super().workspace_shapes(M,N,K,topk,global_num_experts,local_num_experts,expert_tokens_meta,activation)
            from b12x_ep_adapter_v2 import _Base
            return _Base.workspace_shapes(self,M,N,K,topk,global_num_experts,local_num_experts,expert_tokens_meta,activation)
        def apply(self,output,hidden_states,w1,w2,topk_weights,topk_ids,activation,global_num_experts,expert_map,a1q_scale,a2_scale,workspace13,workspace2,expert_tokens_meta,apply_router_weight_on_input):
            if hidden_states.dtype!=torch.uint8:
                return super().apply(output,hidden_states,w1,w2,topk_weights,topk_ids,activation,global_num_experts,expert_map,a1q_scale,a2_scale,workspace13,workspace2,expert_tokens_meta,apply_router_weight_on_input)
            if apply_router_weight_on_input or a1q_scale is None:raise ValueError("FP8 AgRs requires output router weights and explicit UE8M0")
            if expert_map is None or expert_map.data_ptr()!=self._task3_map_ptr or global_num_experts!=self._task3_global_e:raise ValueError("Loaded expert partition mismatch")
            if hidden_states.shape[0]==0:return
            plan=self._plan(tokens=int(hidden_states.shape[0]),topk=int(topk_ids.shape[1]),activation=activation,apply_router_weight_on_input=False)
            return run_prequant(plan=plan,scratch=_vllm_b12x._workspace_as_b12x_scratch(workspace2,plan),payload=hidden_states,scales=a1q_scale,prepared=self._prepared(),topk_weights=_vllm_b12x._normalize_topk_weights(topk_weights),topk_ids=_vllm_b12x._normalize_topk_ids(topk_ids),output=output,expert_map=expert_map)
        @torch.inference_mode()
        def warmup_launches(self,layer,*,token_counts):
            if torch.cuda.is_current_stream_capturing():raise RuntimeError("FP8 warmup must precede graph capture")
            warmup()
            prepared=self._prepared();device=prepared.w1_fp4.device
            topk=int(self.moe_config.experts_per_token);mapping=layer.expert_map
            owned=[gid for gid,lid in enumerate(mapping.detach().cpu().tolist()) if lid>=0]
            owned=torch.tensor(owned,dtype=torch.int32,device=device)
            count=0
            for tokens in warmup_counts(token_counts):
                plan=self._plan(tokens=tokens,topk=topk,activation=layer.activation,apply_router_weight_on_input=False)
                dynamic=plan.launch_plan.implementation=="dynamic"
                a=torch.zeros((tokens,int(prepared.hidden_size)),dtype=torch.bfloat16,device=device)
                q,s=quantize(a) if dynamic else (None,None);out=torch.empty_like(a)
                for dt in (torch.int32,torch.int64):
                    local_ids=torch.arange(topk,device=device)%len(owned)
                    ids=(owned[local_ids] if dynamic else local_ids).to(dt).unsqueeze(0).expand(tokens,-1).contiguous()
                    weights=torch.full((tokens,topk),1/topk,dtype=torch.float32,device=device)
                    scratch=torch.empty((_vllm_b12x._b12x_scratch_nbytes(plan),),dtype=torch.uint8,device=device)
                    if dynamic:
                        run_prequant(plan=plan,scratch=scratch,payload=q,scales=s,prepared=prepared,topk_weights=weights,topk_ids=ids,output=out,expert_map=mapping)
                        # Keep the BF16 semantic fallback capture-ready too.
                        with route_map(mapping):
                            _vllm_b12x._run_b12x_moe_plan(plan=plan,scratch=scratch,hidden_states=a,prepared=prepared,topk_weights=weights,topk_ids=ids,output=out,unit_scale_contract=False)
                    else:
                        _vllm_b12x._run_b12x_moe_plan(plan=plan,scratch=scratch,hidden_states=a,prepared=prepared,topk_weights=weights,topk_ids=ids,output=out,unit_scale_contract=False)
                    count+=1
            return count
    _EXPERTS=PrequantExperts
    return _EXPERTS

def install():
    global _INSTALLED
    if os.environ.get("TASK3_AGRS_FP8_RESEARCH")!="1":raise RuntimeError("Explicit TASK3_AGRS_FP8_RESEARCH=1 required")
    manifest=verify_sources()
    if _INSTALLED:return manifest
    import torch
    from b12x_ep_adapter_v2 import _vllm_b12x
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as naive
    from source_quant import quantize
    from vllm.forward_context import get_forward_context
    original=naive.MoEPrepareAndFinalizeNaiveDPEPModular.prepare
    def prepare(self,a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant=False):
        if not defer_input_quant:
            return original(self,a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant)
        if apply_router_weight_on_input or self._lora_context is not None:raise ValueError("FP8 AgRs excludes input-weighted routing and LoRA")
        if expert_map is None or num_experts!=256 or expert_map.numel()!=256:raise ValueError("FP8 AgRs requires official global E256 EP partition")
        metadata=get_forward_context().dp_metadata
        sizes=None if metadata is None else metadata.get_chunk_sizes_across_dp_rank()
        global_rows=None if sizes is None else sum(int(n) for n in sizes)
        if global_rows is None or not dispatch_uses_fp8(expert_map,global_rows):
            return original(self,a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant)
        q,s=quantize(a1)
        with self._comm_region():
            result=naive.get_ep_group().dispatch(q,topk_weights,topk_ids,is_sequence_parallel=self.is_sequence_parallel,extra_tensors=[s])
        q,weights,ids,extras=result
        if len(extras)!=1:raise ValueError("Expected only one gathered UE8M0 tensor")
        return q,extras[0],None,ids,weights
    if not getattr(_vllm_b12x.B12xExperts,"_task3_ep_research_v2",False):raise RuntimeError("Install EP v2 and mapped-model overlay first")
    naive.MoEPrepareAndFinalizeNaiveDPEPModular.prepare=prepare
    _vllm_b12x.B12xExperts=experts_class()
    _INSTALLED=True
    return manifest
