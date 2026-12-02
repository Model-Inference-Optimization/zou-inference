"""Explicit, process-local global-ID routing fusion candidate.

The map tensor becomes an explicit read-only argument of a new torch custom
operator and the CUDA launch ABI. ContextVar only carries it from the adapter
to the dispatch call during eager execution / graph capture; graph replay
contains the tensor pointer itself, with no Python context dependency.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path

_MAP = ContextVar("task3_b12x_fused_expert_map", default=None)
_INSTALLED = False
_EXPERTS_CLASS = None

def verify_sources():
    root=Path(__file__).resolve().parent
    manifest=json.loads((root/"generation.json").read_text())
    package=Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/b12x")
    for relative,expected in manifest["upstream_sha256"].items():
        if hashlib.sha256((package/relative).read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f"B12X source drift: {relative}")
    for relative,expected in manifest["output_sha256"].items():
        if hashlib.sha256((root/relative).read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f"Fusion source drift: {relative}")
    return manifest

@contextmanager
def route_map(expert_map):
    import torch
    if expert_map.dtype!=torch.int32 or expert_map.ndim!=1 or not expert_map.is_contiguous():
        raise TypeError("expert_map must be contiguous rank-1 int32")
    if expert_map.device.type!="cuda":
        raise ValueError("expert_map must be CUDA")
    token=_MAP.set(expert_map)
    try:yield
    finally:_MAP.reset(token)

def install_dispatch():
    global _INSTALLED
    if _INSTALLED:return
    verify_sources()
    from b12x.moe.fused_moe import _impl
    from . import task3_fusion_impl as fusion
    native_dynamic=_impl._launch_dynamic
    native_micro=_impl._launch_micro
    def dynamic_dispatch(**kwargs):
        mapping=_MAP.get()
        if mapping is None:return native_dynamic(**kwargs)
        if kwargs["a"].device!=mapping.device:
            raise ValueError("expert map and activation must share device")
        return fusion._launch_dynamic(task3_expert_map=mapping,**kwargs)
    def reject_unmapped_micro(**kwargs):
        if _MAP.get() is not None:
            raise RuntimeError("Mapped dynamic dispatch cannot silently enter native micro; use v2 fallback")
        return native_micro(**kwargs)
    _impl._launch_dynamic=dynamic_dispatch
    _impl._launch_micro=reject_unmapped_micro
    _INSTALLED=True

def run(binding, expert_map):
    """Actual fused kernel execution; binding must be a native dynamic plan."""
    install_dispatch()
    if binding.implementation!="dynamic":
        raise ValueError("run() accepts dynamic plans only; use adapter fallback for micro")
    from b12x.moe.fused_moe import _impl
    with route_map(expert_map):
        return _impl.b12x_moe_fp4(binding=binding)

def make_numerical_test_experts(prepared, expert_map, *, topk=6):
    """Same helper contract as EP v2 for the real four-GPU qualifier."""
    from b12x_ep_adapter_v2 import make_numerical_test_experts as make_v2
    instance=make_v2(prepared,expert_map,topk=topk)
    instance.__class__=fused_experts_class()
    return instance

def fused_experts_class():
    global _EXPERTS_CLASS
    if _EXPERTS_CLASS is not None:return _EXPERTS_CLASS
    import torch
    from b12x_ep_adapter_v2 import Task3B12xEPExpertsV2, _Base, _vllm_b12x
    install_dispatch()

    class Task3B12xEPFusedMapExperts(Task3B12xEPExpertsV2):
        """Dynamic path removes route buffers; tiny/micro retains qualified v2."""
        _task3_ep_fused_map=True
        def workspace_shapes(self,M,N,K,topk,global_num_experts,local_num_experts,expert_tokens_meta,activation):
            plan=self._plan(tokens=M,topk=topk,activation=activation,apply_router_weight_on_input=False)
            if plan.launch_plan.implementation!="dynamic":
                return super().workspace_shapes(M,N,K,topk,global_num_experts,local_num_experts,expert_tokens_meta,activation)
            return _Base.workspace_shapes(self,M,N,K,topk,global_num_experts,local_num_experts,expert_tokens_meta,activation)
        def apply(self,output,hidden_states,w1,w2,topk_weights,topk_ids,activation,global_num_experts,expert_map,a1q_scale,a2_scale,workspace13,workspace2,expert_tokens_meta,apply_router_weight_on_input):
            tokens,topk=map(int,topk_ids.shape)
            if not tokens:return
            if not self.moe_config.moe_parallel_config.use_ep:
                return _Base.apply(self,output,hidden_states,w1,w2,topk_weights,topk_ids,activation,global_num_experts,expert_map,a1q_scale,a2_scale,workspace13,workspace2,expert_tokens_meta,apply_router_weight_on_input)
            plan=self._plan(tokens=tokens,topk=topk,activation=activation,apply_router_weight_on_input=apply_router_weight_on_input)
            if plan.launch_plan.implementation!="dynamic":
                return super().apply(output,hidden_states,w1,w2,topk_weights,topk_ids,activation,global_num_experts,expert_map,a1q_scale,a2_scale,workspace13,workspace2,expert_tokens_meta,apply_router_weight_on_input)
            if expert_map is None or expert_map.data_ptr()!=self._task3_map_ptr or global_num_experts!=self._task3_global_e:
                raise ValueError("Fused expert map differs from loaded partition")
            if topk_ids.ndim!=2 or topk_weights.shape!=topk_ids.shape or tokens!=hidden_states.shape[0]:
                raise ValueError("Fused route dimensions mismatch")
            if topk_ids.dtype not in (torch.int32,torch.int64) or topk_weights.dtype!=torch.float32:
                raise TypeError("Invalid route dtype")
            if not topk_ids.is_contiguous() or not topk_weights.is_contiguous():
                raise ValueError("Routes must be contiguous")
            if not plan.launch_plan.deterministic_output or apply_router_weight_on_input:
                raise ValueError("Reentry requires deterministic output-weighted dynamic kernels")
            with route_map(expert_map):
                return _Base.apply(self,output,hidden_states,w1,w2,topk_weights,topk_ids,activation,global_num_experts,None,a1q_scale,a2_scale,workspace13,workspace2,expert_tokens_meta,False)
    _EXPERTS_CLASS = Task3B12xEPFusedMapExperts
    return _EXPERTS_CLASS
