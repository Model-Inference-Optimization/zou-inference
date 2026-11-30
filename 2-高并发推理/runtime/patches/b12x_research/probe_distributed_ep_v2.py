"""Real four-GPU B12X EP operator qualification, separate from service scoring.

Uses synthetic native MXFP4 weights and exercises the adapter's actual apply(),
rank-variable AllGather and BF16 ReduceScatter. It never reads checkpoints.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path


CASES = {
    "balanced": ([32, 32, 32, 32], "random"),
    "k3_verify": ([128, 128, 128, 128], "random"),
    "uneven_idle": ([3, 17, 65, 0], "random"),
    "only_owner_zero": ([4, 0, 3, 1], "owner0"),
}


def ownership(global_e: int, world: int, rank: int, layout: str) -> list[int]:
    if layout == "linear":
        size = global_e // world
        return list(range(rank * size, (rank + 1) * size))
    return list(range(rank, global_e, world))


def self_test() -> None:
    for layout in ("linear", "round_robin"):
        partitions = [ownership(256, 4, rank, layout) for rank in range(4)]
        assert sorted(sum(partitions, [])) == list(range(256))
        maps = [{gid: lid for lid, gid in enumerate(ids)} for ids in partitions]
        for gid in range(256):
            assert sum(gid in mapping for mapping in maps) == 1
            for rank, mapping in enumerate(maps):
                if gid in mapping:
                    assert partitions[rank][mapping[gid]] == gid
    for counts, _ in CASES.values():
        width = max(counts)
        owner = [(rank, row) for rank, count in enumerate(counts) for row in range(count)]
        assert len(owner) == sum(counts)
        assert len({rank * width + row for rank, row in owner}) == sum(counts)
    print(json.dumps({"cpu_contract": "PASS", "gpu_initialized": False}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--adapter-module", default="b12x_ep_adapter_v2")
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--layout", choices=("linear", "round_robin"), default="linear")
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.run_gpu or os.environ.get("CUDA_VISIBLE_DEVICES") != "4,5,6,7":
        raise SystemExit("Explicit --run-gpu and CUDA_VISIBLE_DEVICES=4,5,6,7 required")
    if int(os.environ.get("WORLD_SIZE", "0")) != 4:
        raise SystemExit("Launch with four torchrun workers")
    if args.experts < 24 or args.experts % 4:
        raise SystemExit("Expert count must be >=24 and divisible by four")
    selected = args.cases.split(",")
    if not selected or any(name not in CASES for name in selected):
        raise SystemExit("Unknown case")

    import torch
    import torch.distributed as dist
    from b12x.moe import fused_moe
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    adapter = importlib.import_module(args.adapter_module)
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=600), device_id=device)
    E, H, I, K = args.experts, 4096, 2048, 6
    local_e = E // 4
    owned = ownership(E, 4, rank, args.layout)
    expert_map = torch.full((E,), -1, dtype=torch.int32, device=device)
    owned_tensor = torch.tensor(owned, dtype=torch.int64, device=device)
    expert_map[owned_tensor] = torch.arange(local_e, dtype=torch.int32, device=device)

    # Every rank regenerates identical packed source tensors; preparation uses
    # fresh clones because B12X repacks both weight codes and scales in place.
    torch.manual_seed(17031)
    w1 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
    for packed in (w1, w2):
        magnitude = packed & 0x77
        nonzero = (magnitude | magnitude >> 1 | magnitude >> 2) & 0x11
        packed.bitwise_and_(0x77 | (nonzero << 3))

    def prepare(indices):
        n = len(indices)
        index = torch.tensor(indices, device=device, dtype=torch.int64)
        weight_plan = fused_moe.plan_weights(
            quant_modes="w4a8_mx", source_format="fp4_e8m0_k32", activation="silu",
            params_dtype=torch.bfloat16, num_experts=n, hidden_size=H,
            intermediate_size=I, w13_layout="w31",
        )
        ones = torch.ones(n, dtype=torch.float32, device=device)
        return fused_moe.prepare_weights(
            plan=weight_plan, w1_fp4=w1.index_select(0, index),
            w2_fp4=w2.index_select(0, index),
            w1_blockscale=torch.full((n, 2 * I, H // 32), 120, dtype=torch.uint8, device=device),
            w2_blockscale=torch.full((n, H, I // 32), 120, dtype=torch.uint8, device=device),
            w1_global_scale=ones, w2_global_scale=ones, a1_gscale=ones,
            a2_gscale=ones, params_dtype=torch.bfloat16,
        )

    local = prepare(owned)
    whole = prepare(list(range(E))) if rank == 0 else None
    del w1, w2
    experts = adapter.make_numerical_test_experts(local, expert_map, topk=K)
    empty_weight = torch.empty(0, dtype=torch.uint8, device=device)
    records = []

    def metrics(reference, actual):
        ref, out = reference.float(), actual.float()
        both_zero = not torch.count_nonzero(ref).item() and not torch.count_nonzero(out).item()
        return {
            "relative_l2": float((ref - out).norm() / ref.norm().clamp_min(1e-8)),
            "max_abs": float((ref - out).abs().max()),
            "cosine": 1.0 if both_zero else float(torch.nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0)),
            "finite": bool(torch.isfinite(out).all()),
        }

    for case_index, name in enumerate(selected):
        counts, route_kind = CASES[name]
        capacity, total = max(counts), sum(counts)
        generator = torch.Generator(device="cpu").manual_seed(7300 + rank + 100 * case_index)
        local_x = torch.randn(capacity, H, generator=generator, dtype=torch.float32).to(device, torch.bfloat16) * 0.25
        local_ids = torch.full((capacity, K), -1, dtype=torch.int32, device=device)
        local_weights = torch.zeros(capacity, K, dtype=torch.float32, device=device)
        pool = ownership(E, 4, 0, args.layout) if route_kind == "owner0" else list(range(E))
        ids = [torch.tensor(pool)[torch.randperm(len(pool), generator=generator)[:K]] for _ in range(counts[rank])]
        if ids:
            local_ids[:counts[rank]].copy_(torch.stack(ids).to(device, torch.int32))
            weights = torch.rand(counts[rank], K, generator=generator).to(device)
            weights /= weights.sum(-1, keepdim=True)
            local_weights[:counts[rank]].copy_(weights)

        # Padded transport mirrors variable-size gather semantics. Kernel rows
        # are unpadded before dispatch; output is re-padded for ReduceScatter.
        gx = torch.empty(4 * capacity, H, dtype=local_x.dtype, device=device)
        gi = torch.empty(4 * capacity, K, dtype=torch.int32, device=device)
        gw = torch.empty(4 * capacity, K, dtype=torch.float32, device=device)
        dist.all_gather_into_tensor(gx, local_x)
        dist.all_gather_into_tensor(gi, local_ids)
        dist.all_gather_into_tensor(gw, local_weights)
        row_indices = torch.tensor([r * capacity + i for r, c in enumerate(counts) for i in range(c)], dtype=torch.int64, device=device)
        x, ids, weights = gx[row_indices], gi[row_indices], gw[row_indices]
        out = torch.empty_like(x)
        shapes = experts.workspace_shapes(total, 2 * I, H, K, E, local_e, None, MoEActivation.SILU)
        workspace13 = torch.empty(shapes[0], dtype=torch.bfloat16, device=device)
        workspace2 = torch.empty(shapes[1], dtype=torch.bfloat16, device=device)

        def local_op():
            experts.apply(out, x, empty_weight, empty_weight, weights, ids,
                          MoEActivation.SILU, E, expert_map, None, None,
                          workspace13, workspace2, None, False)

        def distributed_output():
            padded = torch.zeros(4 * capacity, H, dtype=torch.bfloat16, device=device)
            padded[row_indices] = out
            local_result = torch.empty(capacity, H, dtype=torch.bfloat16, device=device)
            dist.reduce_scatter_tensor(local_result, padded, op=dist.ReduceOp.SUM)
            return local_result

        local_op()
        torch.cuda.synchronize()
        workspace2.fill_(float("nan"))
        out.fill_(float("nan"))
        local_op()
        if route_kind == "owner0" and rank != 0:
            assert torch.count_nonzero(out).item() == 0, "Nonowner partial must be exactly zero"
        got = distributed_output()
        gathered = torch.empty(4 * capacity, H, dtype=torch.bfloat16, device=device)
        dist.all_gather_into_tensor(gathered, got)

        if rank == 0:
            plan = fused_moe.plan(fused_moe.Caps(
                max_tokens=total, num_topk=K, device=device, weight_plan=whole.plan,
                core_token_counts=(total,), route_num_experts=0,
                quant_mode="w4a8_mx", frozen=True, deterministic_output=False,
            ))
            specs = plan.scratch_specs()
            scratch = torch.empty(specs[0].shape, dtype=torch.uint8, device=device)
            reference = torch.empty_like(x)
            binding = fused_moe.bind(plan, scratch=scratch, a=x, experts=whole,
                                    topk_weights=weights, topk_ids=ids, output=reference,
                                    input_scales_static=True)
            fused_moe.run(binding=binding)
            torch.cuda.synchronize()
            first = reference.clone()
            fused_moe.run(binding=binding)
            torch.cuda.synchronize()
            record = {"case": name, "counts": counts, "global_rows": total,
                      "geometry": {"E": E, "local_E": local_e, "H": H, "I": I, "topk": K},
                      "layout": args.layout, "full_repeat": metrics(first, reference),
                      "ep_vs_full": metrics(reference, gathered[row_indices])}
            assert record["ep_vs_full"]["finite"]
            assert record["ep_vs_full"]["relative_l2"] <= 0.03, record
            assert record["ep_vs_full"]["cosine"] >= 0.999, record
            records.append(record)
            print(json.dumps(record), flush=True)
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            local_op()
        ids.copy_((ids + local_e) % E)
        graph.replay()
        torch.cuda.synchronize()
        captured = out.clone()
        local_op()
        torch.cuda.synchronize()
        error = metrics(out, captured)
        assert error["finite"] and error["relative_l2"] <= 0.03 and error["cosine"] >= 0.999, error
        graph_results = [None] * 4
        dist.all_gather_object(graph_results, error)
        if rank == 0:
            records[-1]["changed_route_graph_vs_eager_by_rank"] = graph_results
            print(json.dumps({"case": name, "graph_replay": graph_results}), flush=True)
        dist.barrier()

    if rank == 0 and args.results:
        args.results.mkdir(parents=True, exist_ok=False)
        data = {"status": "operator_qualified", "service_score": None,
                "measurement_scope": "synthetic actual four-rank communication and adapter.apply; not full model quality",
                "adapter_file": adapter.__file__,
                "adapter_sha256": hashlib.sha256(Path(adapter.__file__).read_bytes()).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "versions": {name: importlib.metadata.version(name) for name in ("vllm", "torch", "b12x", "flashinfer-python")},
                "physical_gpus": [4, 5, 6, 7], "records": records}
        (args.results / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
