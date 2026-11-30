"""CPU-only source/configuration contract; this does not certify GPU numerics."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from b12x.moe.fused_moe import _impl
from b12x.moe.fused_moe._tuning import MoeDecodeQuery
from b12x.preparation import FrozenMapping
from ownership_planner import choose_config, install_on_expert_class


def query_for(tokens, *, e=64, topk=6):
    return MoeDecodeQuery(
        quant_mode="w4a8_mx", quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32", activation="silu", io_dtype="bfloat16",
        num_experts=e, hidden_size=4096, intermediate_size=2048,
        top_k=topk, num_tokens=tokens, routed_rows=tokens * topk,
        route_num_experts=0, route_logits_dtype=None,
        apply_router_weight_on_input=False, collect_activation_amax=False,
        deterministic_output=False, swiglu_limit=None, swiglu_alpha=1.0,
        swiglu_beta=0.0, w13_layout="w31", weight_layouts=("source_native",),
        w4a16_weight_layout=None, w4a16_scale_format=None,
        w4a16_block_size_m=None, fast_math=True, numerical_recipe=None,
        controls=FrozenMapping(),
    )


def rejects(fn):
    try:
        fn()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("invalid contract was accepted")


def main():
    assert not torch.cuda.is_initialized(), "CPU test initialized CUDA"
    device = SimpleNamespace(compute_capability=(12, 0), sm_count=188)
    rows = []
    for tokens, expected_tile in ((128, 16), (384, 16), (512, 16), (1024, 32), (2048, 64), (8192, 64)):
        query = query_for(tokens)
        config, decision = choose_config(query, global_experts=256, device=device)
        assert config.dynamic_tile_m == expected_tile
        assert query.routed_rows == tokens * 6
        assert decision.full_route_capacity == tokens * 6
        assert decision.expected_local_routes == (tokens * 6 + 3) // 4
        native = _impl._heuristic_moe_decode_config(query, device)
        assert native.dynamic_tile_m == decision.native_tile_m
        for strategy, tile in (("m16", 16), ("m32", 32)):
            candidate, _ = choose_config(query, global_experts=256, device=device, strategy=strategy)
            assert candidate.dynamic_tile_m == tile and candidate.dynamic_route_mode == "grouped"
        rows.append(decision.to_dict())
    for e, ge in ((8, 32), (64, 256)):
        q = query_for(4, e=e)
        direct, _ = choose_config(q, global_experts=ge, device=device, strategy="direct")
        assert direct.dynamic_route_mode == "direct"
        rejects(lambda: choose_config(query_for(6, e=e), global_experts=ge, device=device, strategy="direct"))
    rejects(lambda: choose_config(query_for(32), global_experts=257, device=device))
    rejects(lambda: choose_config(replace(query_for(32), deterministic_output=True), global_experts=256, device=device))
    rejects(lambda: choose_config(replace(query_for(32), routed_rows=48), global_experts=256, device=device))
    rejects(lambda: choose_config(replace(query_for(32), source_format="modelopt_nvfp4"), global_experts=256, device=device))
    class Unrelated:
        pass
    rejects(lambda: install_on_expert_class(Unrelated))
    assert not torch.cuda.is_initialized(), "CPU test initialized CUDA"
    result = {
        "ok": True, "kind": "CPU source/config contract only; GPU not tested",
        "cuda_initialized": torch.cuda.is_initialized(), "decisions": rows,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__), Path(__file__).with_name("ownership_planner.py"))},
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
