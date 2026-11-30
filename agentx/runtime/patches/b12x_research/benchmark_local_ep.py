"""Operator-only, single-GPU B12x sparse-EP compute microbenchmark.

This does not load a model, issue collectives, activate the adapter, or estimate
service TPS. All M values mean gathered/global input rows seen by each E64 rank.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import statistics
import sys
import warnings


def emit(record):
    print(json.dumps(record, sort_keys=True, default=str), flush=True)


def candidate_specs(backend, tiles, routed_rows, sm_count):
    specs = [("default", {})]
    if backend == "dynamic":
        for tile in tiles:
            for route in ("direct", "grouped"):
                specs.append((f"m{tile}-{route}", {
                    "dynamic_tile_m": tile, "dynamic_route_mode": route,
                    "max_active_clusters": None,
                }))
        # Installed B12x's repacked-decode limit is 64 routed rows.
        # Larger shapes cannot legally tune this launch cap.
        if routed_rows <= 64:
            for tile in (16, 32):
                for cap in (max(1, sm_count // 2), sm_count, 2 * sm_count):
                    specs.append((f"m{tile}-grouped-grid{cap}", {
                        "dynamic_tile_m": tile, "dynamic_route_mode": "grouped",
                        "max_active_clusters": cap,
                    }))
    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--tokens", default="32,192,768,4096")
    parser.add_argument("--owner-rank", type=int, default=0, choices=range(4))
    parser.add_argument("--tiles", default="16,32,64,128")
    parser.add_argument("--default-only", action="store_true")
    parser.add_argument("--timer", choices=("cupti", "cuda-event-flush"), default="cupti")
    parser.add_argument("--samples", type=int, default=80)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--max-relative-l2", type=float, default=0.03)
    parser.add_argument("--min-cosine", type=float, default=0.999)
    args = parser.parse_args()
    if args.self_test:
        assert candidate_specs("micro", [16, 32], 6, 100) == [("default", {})]
        assert len(candidate_specs("dynamic", [16, 32], 768 * 6, 100)) == 5
        assert len(candidate_specs("dynamic", [16, 32], 8 * 6, 100)) == 11
        assert all("max_active_clusters" not in d or d["max_active_clusters"] is None
                   for _, d in candidate_specs("dynamic", [16, 32], 65, 100))
        emit({"self_test": "PASS", "gpu_initialized": False})
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not args.run_gpu or visible not in ("4", "5", "6", "7"):
        raise SystemExit("Requires --run-gpu and exactly one authorized CUDA_VISIBLE_DEVICES=4|5|6|7")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise SystemExit("Single-GPU compute ablation only; do not launch with torchrun")
    tokens_list = [int(x) for x in args.tokens.split(",")]
    tiles = [int(x) for x in args.tiles.split(",")]
    if (not tokens_list or min(tokens_list) < 1 or max(tokens_list) > 32768
            or any(x not in (16, 32, 64, 128) for x in tiles)
            or min(args.samples, args.warmup, args.rounds) < 1
            or args.max_relative_l2 <= 0 or not 0 < args.min_cosine <= 1):
        raise SystemExit("Invalid shape/timing/tolerance argument")

    # Never silently accept the helper's fallback: captured closure inputs may
    # not be rotated. The explicit event alternative flushes before each graph.
    if args.timer == "cupti":
        try:
            from cupti import cupti  # noqa: F401
            if int(importlib.metadata.version("cupti-python").split(".")[0]) < 13:
                raise RuntimeError("CUPTI version is below 13")
        except (ImportError, importlib.metadata.PackageNotFoundError, RuntimeError) as exc:
            raise SystemExit("CUPTI >=13 unavailable; explicitly select --timer cuda-event-flush if desired") from exc
    import torch
    from dataclasses import replace
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe._preparation import _codec_scalar, _control_snapshot
    from b12x.moe.fused_moe._tuning import MoeDecodeQuery, validate_moe_decode_config
    from b12x.preparation import detect_device
    from flashinfer.testing import bench_gpu_time_with_cupti
    from flashinfer.testing.utils import get_l2_cache_size
    from b12x_ep_adapter import remap_routes_into

    torch.cuda.set_device(0)
    torch.manual_seed(17031)
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    identity = detect_device(dev).identity
    if (props.major, props.minor) != (12, 0):
        raise SystemExit("This research benchmark is scoped to SM120")
    E, LOCAL_E, H, I, K, DP = 256, 64, 4096, 2048, 6, 4
    scrub_bytes = max(256 * 1024 * 1024, 2 * get_l2_cache_size(dev)) if args.timer == "cuda-event-flush" else 0
    scrub = torch.empty(scrub_bytes, dtype=torch.uint8, device=dev) if scrub_bytes else None
    versions = {}
    for package in ("torch", "vllm", "b12x", "flashinfer-python", "cupti-python"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "distribution-name-unavailable"
    emit({
        "kind": "metadata", "command": sys.argv, "gpu": props.name,
        "physical_gpu": visible, "sm": [props.major, props.minor],
        "sm_count": props.multi_processor_count, "versions": versions,
        "cuda": torch.version.cuda, "owner_rank": args.owner_rank,
        "global_experts": E, "local_experts": LOCAL_E,
        "hidden": H, "intermediate": I, "topk": K, "assumed_dp": DP,
        "weight_dtype": "native MXFP4 E2M1 + E8M0 K32",
        "input_output_dtype": "BF16", "execution_mode": "w4a8_mx",
        "timer": args.timer, "cuda_graph": True, "cold_l2_cache": True,
        "event_scrub_bytes": scrub_bytes, "event_scrub_boundary": "before start event; excluded",
        "timed_boundary": "B12x local partial including internal resets; optional route remap",
        "excluded": "allocation/JIT/planning/gather/reduce-scatter/model/attention/Python wall time",
        "flop_formula": "6 * owned_routes * hidden * intermediate (2 gate/up GEMMs + down; FMA=2)",
        "flop_caveat": "Useful routed GEMM work only; excludes padding, quantization, activation and routing",
        "tolerance": {"max_relative_l2": args.max_relative_l2, "min_cosine": args.min_cosine},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "b12x_environment": {k: v for k, v in os.environ.items() if k.startswith("B12X_")},
    })

    # One E64 owner only; no extra E256 reference copy. This is a performance
    # comparison against the already separately qualified local default path.
    w1 = torch.randint(0, 256, (LOCAL_E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (LOCAL_E, H, I // 2), dtype=torch.uint8, device=dev)
    s1 = torch.full((LOCAL_E, 2 * I, H // 32), 120, dtype=torch.uint8, device=dev)
    s2 = torch.full((LOCAL_E, H, I // 32), 120, dtype=torch.uint8, device=dev)
    for weight in (w1, w2):
        magnitude = weight & 0x77
        nonzero = (magnitude | (magnitude >> 1) | (magnitude >> 2)) & 0x11
        weight.bitwise_and_(0x77 | (nonzero << 3))
    weight_plan = fused_moe.plan_weights(
        quant_modes="w4a8_mx", source_format="fp4_e8m0_k32", activation="silu",
        params_dtype=torch.bfloat16, num_experts=LOCAL_E,
        hidden_size=H, intermediate_size=I, w13_layout="w31",
    )
    ones = torch.ones(LOCAL_E, dtype=torch.float32, device=dev)
    experts = fused_moe.prepare_weights(
        plan=weight_plan, w1_fp4=w1, w2_fp4=w2, w1_blockscale=s1,
        w2_blockscale=s2, w1_global_scale=ones, w2_global_scale=ones,
        a1_gscale=ones, a2_gscale=ones, params_dtype=torch.bfloat16,
    )
    # These original source allocations are now repacked in-place and owned by
    # experts. Never prepare them again or use them as unrepacked references.
    mapping = torch.full((E,), -1, dtype=torch.int32, device=dev)
    lo = args.owner_rank * LOCAL_E
    mapping[lo:lo + LOCAL_E] = torch.arange(LOCAL_E, dtype=torch.int32, device=dev)

    def query_for(caps):
        return MoeDecodeQuery(
            quant_mode=caps.quant_mode, quant_modes=tuple(sorted(weight_plan.quant_modes)),
            source_format=weight_plan.source_format, activation=weight_plan.activation,
            io_dtype=weight_plan.io_dtype, num_experts=LOCAL_E, hidden_size=H,
            intermediate_size=I, top_k=K, num_tokens=caps.max_tokens,
            routed_rows=caps.max_tokens * K, route_num_experts=0,
            route_logits_dtype=None, apply_router_weight_on_input=False,
            collect_activation_amax=False, deterministic_output=False,
            swiglu_limit=_codec_scalar(caps.swiglu_limit),
            swiglu_alpha=_codec_scalar(caps.swiglu_alpha),
            swiglu_beta=_codec_scalar(caps.swiglu_beta), w13_layout=weight_plan.w13_layout,
            weight_layouts=tuple(sorted(x.value for x in weight_plan.weight_layouts)),
            w4a16_weight_layout=weight_plan.w4a16_weight_layout,
            w4a16_scale_format=weight_plan.w4a16_scale_format,
            w4a16_block_size_m=None, fast_math=True, numerical_recipe=None,
            controls=_control_snapshot(),
        )

    def compare(reference, actual):
        a, b = reference.float(), actual.float()
        if not torch.isfinite(b).all().item():
            raise AssertionError("nonfinite candidate output")
        norm = a.norm()
        relative = float((a - b).norm() / norm.clamp_min(1e-8))
        cosine = (1.0 if not torch.count_nonzero(a).item() and not torch.count_nonzero(b).item()
                  else float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)))
        if relative > args.max_relative_l2 or cosine < args.min_cosine:
            raise AssertionError(f"coarse numerical gate failed: relative_l2={relative}, cosine={cosine}")
        return {"relative_l2": relative, "cosine": cosine,
                "max_abs": float((a - b).abs().max())}

    for m in tokens_list:
        x = torch.randn(m, H, dtype=torch.bfloat16, device=dev) * 0.25
        ids = torch.rand(m, E, device=dev).topk(K, dim=1).indices.to(torch.int32).contiguous()
        weights = torch.rand(m, K, dtype=torch.float32, device=dev)
        weights /= weights.sum(dim=1, keepdim=True)
        owns = (ids >= lo) & (ids < lo + LOCAL_E)
        native_ids = torch.where(owns, ids - lo, -1).contiguous()
        native_weights = torch.where(owns, weights, 0.0).contiguous()
        local_ids, local_weights = torch.empty_like(ids), torch.empty_like(weights)
        remap_routes_into(ids, weights, mapping, local_ids, local_weights, LOCAL_E)
        assert torch.equal(local_ids, native_ids) and torch.equal(local_weights, native_weights)
        saved_ids, saved_native_ids = ids.clone(), native_ids.clone()
        owned_routes = int(owns.sum())
        counts = [(m + DP - 1 - r) // DP for r in range(DP)]
        caps = fused_moe.Caps(
            max_tokens=m, num_topk=K, device=dev, weight_plan=experts.plan,
            core_token_counts=(m,), route_num_experts=0, quant_mode="w4a8_mx",
            frozen=True, deterministic_output=False,
        )
        query = query_for(caps)

        def make_binding(configuration, route_ids, route_weights):
            validate_moe_decode_config(query, configuration, identity)
            plan = fused_moe.plan(replace(caps, decode_config=configuration))
            if plan.launch_plan.deterministic_output:
                raise ValueError("unqualified deterministic route-output plan")
            specs = plan.scratch_specs()
            if len(specs) != 1 or specs[0].dtype != torch.uint8:
                raise ValueError("unexpected B12x scratch ABI")
            scratch = torch.empty(specs[0].shape, dtype=torch.uint8, device=dev)
            output = torch.empty_like(x)
            binding = fused_moe.bind(
                plan, scratch=scratch, a=x, experts=experts,
                topk_weights=route_weights, topk_ids=route_ids,
                output=output, input_scales_static=True,
            )
            return plan, scratch, output, binding

        base = make_binding(caps.decode_config, native_ids, native_weights)
        fused_moe.run(binding=base[3])
        torch.cuda.synchronize()
        reference = base[2].clone()
        fused_moe.run(binding=base[3])
        torch.cuda.synchronize()
        repeat_noise = compare(reference, base[2])
        common = {"global_m": m, "illustrative_balanced_dp_source_rows": counts,
                  "owned_routes": owned_routes, "total_routes": m * K,
                  "default_config": caps.decode_config.to_dict(), "repeat_noise": repeat_noise}
        emit({"kind": "shape", **common})
        specs = [("default", {})] if args.default_only else candidate_specs(
            caps.decode_config.backend, tiles, m * K, props.multi_processor_count)
        candidates, seen = [], set()
        for label, override in specs:
            configuration = replace(caps.decode_config, **override)
            key = json.dumps(configuration.to_dict(), sort_keys=True)
            if key not in seen:
                seen.add(key)
                candidates.append((label, configuration))
        observations = {}
        for round_index in range(args.rounds):
            ordered = list(candidates)
            random.Random(17031 + m + round_index).shuffle(ordered)
            for label, configuration in ordered:
                try:
                    native = make_binding(configuration, native_ids, native_weights)
                    wrapped = make_binding(configuration, local_ids, local_weights)
                except (ValueError, NotImplementedError) as exc:
                    emit({"kind": "unsupported", "global_m": m, "config": label,
                          "round": round_index, "reason": str(exc)})
                    continue

                def native_op():
                    fused_moe.run(binding=native[3])

                def remap_op():
                    remap_routes_into(ids, weights, mapping, local_ids, local_weights, LOCAL_E)
                    fused_moe.run(binding=wrapped[3])

                arms = [("native_local_ids", native_op, native),
                        ("remap_plus_local", remap_op, wrapped)]
                if round_index % 2:
                    arms.reverse()
                for arm, op, bundle in arms:
                    # JIT, warmup and poisoned-scratch validation are untimed.
                    for _ in range(3):
                        op()
                    torch.cuda.synchronize()
                    bundle[1].fill_(0x7f)
                    bundle[2].fill_(float("nan"))
                    op()
                    torch.cuda.synchronize()
                    numerical = compare(reference, bundle[2])
                    # Each tuned lowering must also clear an all-nonlocal row
                    # batch. Restore source values before capture and timing.
                    ids.fill_((lo + LOCAL_E) % E)
                    native_ids.fill_(-1)
                    bundle[2].fill_(float("nan"))
                    op()
                    torch.cuda.synchronize()
                    if torch.count_nonzero(bundle[2]).item() != 0:
                        raise AssertionError("all-nonlocal partial is not exactly zero")
                    ids.copy_(saved_ids)
                    native_ids.copy_(saved_native_ids)
                    op()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        op()
                    graph.replay()
                    torch.cuda.synchronize()
                    graph_numerical = compare(reference, bundle[2])
                    messages = []
                    if args.timer == "cupti":
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            times = bench_gpu_time_with_cupti(
                                op, dry_run_iters=args.warmup, repeat_iters=args.samples,
                                use_cuda_graph=True, cold_l2_cache=True,
                            )
                        messages = [str(w.message) for w in caught]
                        if any("falling back" in x.lower() for x in messages):
                            raise RuntimeError("CUPTI fallback rejected: " + "; ".join(messages))
                    else:
                        # All work uses the same stream. The large scrub finishes
                        # before the start event and is excluded from event time.
                        # Events include graph launch gaps; CUPTI activity time
                        # is a different measurement boundary, never mix them.
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        for warmup_index in range(args.warmup):
                            scrub.fill_(warmup_index % 256)
                            graph.replay()
                        torch.cuda.synchronize()
                        times = []
                        for sample in range(args.samples):
                            scrub.fill_(sample % 256)
                            start.record()
                            graph.replay()
                            end.record()
                            end.synchronize()
                            times.append(start.elapsed_time(end))
                    times = [float(t) for t in times]
                    if not times or any(t <= 0 for t in times):
                        raise RuntimeError("Invalid CUPTI sample duration")
                    median_ms = statistics.median(times)
                    observations.setdefault((arm, label), []).extend(times)
                    emit({"kind": "timing", **common, "round": round_index,
                          "arm": arm, "config": label, "configuration": configuration.to_dict(),
                          "timer": args.timer,
                          "implementation": bundle[0].launch_plan.implementation,
                          "median_ms": median_ms, "samples_ms": times,
                          "useful_tflops": 6 * owned_routes * H * I / (median_ms * 1e9),
                          "numerical": numerical, "graph_numerical": graph_numerical,
                          "zero_local": "PASS",
                          "warnings": messages})
                    del graph
                del native, wrapped
        for arm in ("native_local_ids", "remap_plus_local"):
            scores = [(statistics.median(ts), label) for (name, label), ts in observations.items() if name == arm]
            if scores:
                best_ms, label = min(scores)
                emit({"kind": "best", "global_m": m, "arm": arm,
                      "config": label, "median_ms": best_ms,
                      "useful_tflops": 6 * owned_routes * H * I / (best_ms * 1e9),
                      "configurations_measured": len(scores),
                      "scope": "synthetic single-rank compute only; no collectives or service TPS"})
        del base
    emit({"kind": "complete", "qualification": "coarse synthetic checks only; real-model validation remains required"})


if __name__ == "__main__":
    main()
