"""Full-model registration and pre-capture compilation of mapped B12X kernels."""
from __future__ import annotations
from contextlib import nullcontext
import os
import torch
from b12x_ep_adapter_v2 import _vllm_b12x
from fusion_entry import fused_experts_class, route_map

def warmup_counts(token_counts):
    local = {int(x) for x in token_counts if int(x) > 0}
    if not local:
        return ()
    global_max = 4 * max(local)
    counts = local | {4 * x for x in local}
    counts.update(x for x in (512, 1024, 1536) if x <= global_max)
    return tuple(sorted(counts))

class Task3B12xEPFusedGlobalModelExperts(fused_experts_class()):
    """Official E256 model specialization; maps routes inside dynamic CUDA."""
    @torch.inference_mode()
    def warmup_launches(self, layer, *, token_counts):
        if not self.moe_config.moe_parallel_config.use_ep:
            return super().warmup_launches(layer, token_counts=token_counts)
        if _vllm_b12x._is_current_stream_capturing():
            raise RuntimeError("Mapped B12X warmup must finish before CUDA capture")
        mapping = layer.expert_map
        if mapping is None or mapping.data_ptr() != self._task3_map_ptr:
            raise ValueError("Warmup must use the loaded expert partition")
        if bool(layer.apply_router_weight_on_input):
            raise ValueError("Mapped EP requires output-weighted routing")
        prepared = self._prepared()
        device = prepared.w1_fp4.device
        topk = int(self.moe_config.experts_per_token)
        owned = [gid for gid, lid in enumerate(mapping.detach().cpu().tolist()) if lid >= 0]
        if len(owned) != int(prepared.num_experts):
            raise ValueError("Warmup ownership differs from prepared weights")
        owned_ids = torch.tensor(owned, dtype=torch.int32, device=device)
        count = 0
        # Each shape populates the exact frozen plan cache used by capture.
        # A native plan signature can hide a different ownership tile regime.
        for tokens, route_dtype in ((n, dt) for n in warmup_counts(token_counts)
                                    for dt in (torch.int32, torch.int64)):
            plan = self._plan(tokens=tokens, topk=topk, activation=layer.activation,
                              apply_router_weight_on_input=False)
            mapped = plan.launch_plan.implementation == "dynamic"
            hidden = torch.zeros((tokens, int(prepared.hidden_size)),
                                 dtype=self.moe_config.in_dtype, device=device)
            output = torch.empty_like(hidden)
            ids = torch.arange(topk, device=device, dtype=torch.int64)
            ids = ids.remainder(int(prepared.num_experts))
            ids = (owned_ids[ids] if mapped else ids.to(torch.int32))
            ids = ids.to(route_dtype).unsqueeze(0).expand(tokens, -1).contiguous()
            weights = torch.full((tokens, topk), 1.0/topk,
                                 dtype=torch.float32, device=device)
            scratch = torch.empty((_vllm_b12x._b12x_scratch_nbytes(plan),),
                                  dtype=torch.uint8, device=device)
            with route_map(mapping) if mapped else nullcontext():
                _vllm_b12x._run_b12x_moe_plan(
                    plan=plan, scratch=scratch, hidden_states=hidden,
                    prepared=prepared, topk_weights=weights, topk_ids=ids,
                    output=output, unit_scale_contract=self._quant_mode == "w4a16")
            count += 1
        return count

def install():
    if os.environ.get("TASK3_ENABLE_B12X_EP_RESEARCH") != "1":
        raise RuntimeError("Explicit B12X EP opt-in required")
    if os.environ.get("TASK3_B12X_EP_FUSED_MAP") != "1":
        raise RuntimeError("Explicit mapped-kernel opt-in required")
    if not getattr(_vllm_b12x.B12xExperts, "_task3_ep_research_v2", False):
        raise RuntimeError("Install EP v2 and its planner before mapped kernels")
    _vllm_b12x.B12xExperts = Task3B12xEPFusedGlobalModelExperts
    return Task3B12xEPFusedGlobalModelExperts

def make_numerical_test_experts(prepared, expert_map, *, topk=6):
    from fusion_entry import make_numerical_test_experts as make
    instance = make(prepared, expert_map, topk=topk)
    instance.__class__ = Task3B12xEPFusedGlobalModelExperts
    return instance
