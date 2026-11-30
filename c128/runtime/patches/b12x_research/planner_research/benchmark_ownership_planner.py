"""Single-GPU masked-EP expert kernel comparison, not a service score.

Runs only after the parent runner has reserved the permitted GPU. Weights are
synthetic native MXFP4, with the real local E64/H4096/I2048/topk6 geometry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--tokens", default="128,512")
    parser.add_argument("--strategies", default="native,ownership,m32")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    if not args.run_gpu or os.environ.get("CUDA_VISIBLE_DEVICES") != "4":
        raise SystemExit("Requires --run-gpu and CUDA_VISIBLE_DEVICES=4")
    if args.results.exists():
        raise SystemExit("results path must be new")
    if min(args.iterations, args.repeats) < 1:
        raise SystemExit("positive iterations and repeats required")
    import torch
    from b12x.moe import fused_moe
    from ownership_planner import make_caps

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    global_e, local_e, H, I, K = 256, 64, 4096, 2048, 6
    torch.manual_seed(17031)
    w1 = torch.randint(0, 256, (local_e, 2 * I, H // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (local_e, H, I // 2), dtype=torch.uint8, device=device)
    for packed in (w1, w2):
        magnitude = packed & 0x77
        nonzero = (magnitude | magnitude >> 1 | magnitude >> 2) & 0x11
        packed.bitwise_and_(0x77 | (nonzero << 3))
    weight_plan = fused_moe.plan_weights(
        quant_modes="w4a8_mx", source_format="fp4_e8m0_k32", activation="silu",
        params_dtype=torch.bfloat16, num_experts=local_e, hidden_size=H,
        intermediate_size=I, w13_layout="w31",
    )
    ones = torch.ones(local_e, dtype=torch.float32, device=device)
    experts = fused_moe.prepare_weights(
        plan=weight_plan, w1_fp4=w1, w2_fp4=w2,
        w1_blockscale=torch.full((local_e, 2 * I, H // 32), 120, dtype=torch.uint8, device=device),
        w2_blockscale=torch.full((local_e, H, I // 32), 120, dtype=torch.uint8, device=device),
        w1_global_scale=ones, w2_global_scale=ones, a1_gscale=ones,
        a2_gscale=ones, params_dtype=torch.bfloat16,
    )
    records = []
    for M in map(int, args.tokens.split(",")):
        x = torch.randn(M, H, dtype=torch.bfloat16, device=device) * .25
        # The same 1/4-owned route distribution as EP, with complete global
        # router weights retained: masking never renormalizes local weights.
        global_ids = torch.rand(M, global_e, device=device).topk(K, dim=-1).indices.to(torch.int32)
        ids = torch.where(global_ids < local_e, global_ids, -1).contiguous()
        weights = torch.rand(M, K, dtype=torch.float32, device=device)
        weights /= weights.sum(-1, keepdim=True)
        weights = torch.where(ids >= 0, weights, 0.).contiguous()
        reference = None
        for strategy in args.strategies.split(","):
            base = fused_moe.Caps(
                max_tokens=M, num_topk=K, device=device, weight_plan=experts.plan,
                core_token_counts=(M,), route_num_experts=0,
                quant_mode="w4a8_mx", frozen=True, deterministic_output=False,
            )
            caps, decision = make_caps(base, global_experts=global_e, strategy=strategy)
            plan = fused_moe.plan(caps)
            scratch = torch.empty(plan.scratch_specs()[0].shape, dtype=torch.uint8, device=device)
            out = torch.empty_like(x)
            binding = fused_moe.bind(
                plan, scratch=scratch, a=x, experts=experts,
                topk_weights=weights, topk_ids=ids, output=out,
                input_scales_static=True,
            )
            for _ in range(3):
                fused_moe.run(binding=binding)
            torch.cuda.synchronize()
            if reference is None:
                reference = out.clone()
            rel = float((out.float() - reference.float()).norm() / reference.float().norm().clamp_min(1e-8))
            cosine = float(torch.nn.functional.cosine_similarity(out.float().flatten(), reference.float().flatten(), dim=0))
            finite = bool(torch.isfinite(out).all())
            if not (finite and rel <= .03 and cosine >= .999):
                raise AssertionError({"strategy": strategy, "M": M, "relative_l2": rel, "cosine": cosine})
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fused_moe.run(binding=binding)
            original_ids = ids.clone()
            ids.copy_(torch.where(ids >= 0, (ids + 13) % local_e, -1))
            graph.replay()
            torch.cuda.synchronize()
            captured = out.clone()
            fused_moe.run(binding=binding)
            torch.cuda.synchronize()
            graph_rel = float((out.float() - captured.float()).norm() / out.float().norm().clamp_min(1e-8))
            graph_cosine = float(torch.nn.functional.cosine_similarity(out.float().flatten(), captured.float().flatten(), dim=0))
            if not (bool(torch.isfinite(captured).all()) and graph_rel <= .03 and graph_cosine >= .999):
                raise AssertionError({"strategy": strategy, "M": M, "graph_relative_l2": graph_rel, "graph_cosine": graph_cosine})
            ids.copy_(original_ids)
            graph.replay()
            torch.cuda.synchronize()
            samples = []
            for _ in range(args.repeats):
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                for _ in range(args.iterations):
                    graph.replay()
                end.record()
                end.synchronize()
                samples.append(begin.elapsed_time(end) / args.iterations)
            record = {
                **decision.to_dict(), "valid_local_routes": int(torch.count_nonzero(ids >= 0)),
                "relative_l2_vs_first": rel, "cosine_vs_first": cosine,
                "changed_route_graph_relative_l2": graph_rel,
                "changed_route_graph_cosine": graph_cosine,
                "finite": finite, "graph_ms_samples": samples,
                "graph_ms_median": statistics.median(samples),
                "scratch_bytes": scratch.numel(),
            }
            records.append(record)
            print(json.dumps(record), flush=True)
    result = {
        "status": "kernel_microbenchmark_only", "service_score": None,
        "physical_gpu": 4, "geometry": {"global_E": global_e, "local_E": local_e, "H": H, "I": I, "topk": K},
        "scope": "synthetic owned-expert math; excludes adapter remap, communication, attention, and model quality",
        "records": records,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__), Path(__file__).with_name("ownership_planner.py"))},
    }
    args.results.mkdir(parents=True, exist_ok=False)
    (args.results / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
