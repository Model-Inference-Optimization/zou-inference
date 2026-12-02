"""Bounded real EP4 packet-AG / deterministic expert / BF16-RS gate.

Two private lanes; resident expert regions are deliberately serialized.
Graph testing covers changed-input expert operators, not graph collectives or DBO.
No model/checkpoint/service is read or started. Import is CPU-only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import traceback

ROOT = Path(__file__).resolve().parent
H, I, E, GLOBAL_E, K = 4096, 2048, 64, 256, 6
MAX_L2, MIN_COSINE = 0.03, 0.999


def sizes_matrix(text):
    matrix = [tuple(map(int, group.split(","))) for group in text.split(";")]
    if not matrix or any(len(c) != 4 or min(c) < 0 or max(c) > 8576 or not 0 < sum(c) <= 34304 for c in matrix):
        raise ValueError("Bounded four-rank counts: 0..8576 per rank, positive global count <=34304")
    return matrix


def storage_range(tensor):
    return tensor.data_ptr(), tensor.numel() * tensor.element_size()


def disjoint(left, right):
    a, n = left; b, m = right
    return n == 0 or m == 0 or a + n <= b or b + m <= a


def make_weights(t, fused, device, rank):
    # Exact weight recipe of existing real distributed FP8 gate, unchanged.
    t.manual_seed(17071 + rank)
    w1 = t.randint(0, 256, (E, 2 * I, H // 2), dtype=t.uint8, device=device)
    w2 = t.randint(0, 256, (E, H, I // 2), dtype=t.uint8, device=device)
    for weight in (w1, w2):
        magnitude = weight & 0x77
        nonzero = (magnitude | magnitude >> 1 | magnitude >> 2) & 0x11
        weight.bitwise_and_(0x77 | (nonzero << 3))
    ones = t.ones(E, device=device)
    plan = fused.plan_weights(quant_modes="w4a8_mx", source_format="fp4_e8m0_k32",
        activation="silu", params_dtype=t.bfloat16, num_experts=E,
        hidden_size=H, intermediate_size=I, w13_layout="w31")
    return fused.prepare_weights(plan=plan, w1_fp4=w1, w2_fp4=w2,
        w1_blockscale=t.full((E, 2 * I, H // 32), 120, dtype=t.uint8, device=device),
        w2_blockscale=t.full((E, H, I // 32), 120, dtype=t.uint8, device=device),
        w1_global_scale=ones, w2_global_scale=ones, a1_gscale=ones,
        a2_gscale=ones, params_dtype=t.bfloat16)


def inputs(t, device, counts, rank, lane, pattern, dtype):
    n = counts[rank]
    seed = 7300 + lane * 97 + (1 if pattern == "B" else 0)
    generator = t.Generator(device="cpu").manual_seed(seed + rank)
    a = (t.randn((n, H), generator=generator) * (0.25 if pattern == "A" else 0.5)).to(device, t.bfloat16)
    ids = ((t.arange(n, device=device)[:, None] * 11 +
            t.arange(K, device=device)[None, :] * 37 + seed + rank * 13) % GLOBAL_E).to(dtype)
    weights = t.rand((n, K), generator=generator).to(device)
    weights /= weights.sum(-1, keepdim=True)
    if n:
        a[0, :32] = 0
    if pattern == "B":
        # All valid routes owned by rank0; explicit invalid slots have no producer.
        ids.copy_(((t.arange(n * K, device=device).reshape(n, K) + lane * 7) % E * 4).to(dtype))
        if n:
            ids[::2, 0] = -1
            ids[::3, 1] = GLOBAL_E
    return a, weights, ids


def metrics(t, reference, actual):
    a, b = reference.float().flatten(), actual.float().flatten()
    if a.numel() == 0:
        return dict(finite=True, relative_l2=0.0, cosine=1.0)
    finite = bool(t.isfinite(a).all() and t.isfinite(b).all())
    zero = bool(t.count_nonzero(a) == 0 and t.count_nonzero(b) == 0)
    result = dict(finite=finite,
        relative_l2=float((a - b).norm() / a.norm().clamp_min(1e-8)),
        cosine=1.0 if zero else float(t.nn.functional.cosine_similarity(a, b, dim=0)))
    return result


def checked(result):
    if not result["finite"] or result["relative_l2"] > MAX_L2 or result["cosine"] < MIN_COSINE:
        raise AssertionError(result)
    return result


class Evidence:
    def __init__(self, directory, rank):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory, self.rank = directory, rank
        self.file = (directory / f"rank{rank}.jsonl").open("x", buffering=1)

    def emit(self, event, **fields):
        value = dict(rank=self.rank, event=event, **fields)
        self.file.write(json.dumps(value, default=str) + "\n")
        if self.rank == 0:
            print(json.dumps(value, default=str), flush=True)


class Case:
    def __init__(self, runtime, stack, helper, counts, dtype, prepared, evidence):
        self.rt, self.s, self.helper = runtime, stack, helper
        self.t, self.counts, self.dtype = runtime.torch, counts, dtype
        self.ev, self.prepared = evidence, prepared
        self.total = sum(counts)
        self.device = prepared.w1_fp4.device
        from reentry_packet.packet_layout import PacketLayout
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        self.layout = PacketLayout.make(H, K, self.t.empty((), dtype=dtype).element_size())
        self.activation = MoEActivation.SILU
        manager = runtime.get_ep_group().device_communicator.all2all_manager
        self.group = manager._get_comm_group(False)
        # Explicit non-default stream permits the optional operator graph gate.
        # Initialization finishes on the caller stream before it is consumed.
        self.compute = self.t.cuda.Stream(device=self.device)
        self.last_compute = None
        self.lanes = []
        for lane in range(2):
            mapping = self.t.full((GLOBAL_E,), -1, dtype=self.t.int32, device=self.device)
            mapping[self.t.arange(runtime.rank, GLOBAL_E, 4, device=self.device)] = self.t.arange(E, dtype=self.t.int32, device=self.device)
            experts = stack.adapter.make_numerical_test_experts(prepared, mapping, topk=K)
            experts.__class__ = stack.experts_class
            plan = experts._plan(tokens=self.total, topk=K, activation=self.activation,
                apply_router_weight_on_input=False)
            route_specs = [spec for spec in plan._core_workspace_plan.tensor_specs if spec.name == "route_output"]
            if len(route_specs) != 1 or tuple(route_specs[0].shape) != (self.total * K, H) or not plan.launch_plan.deterministic_output:
                raise RuntimeError("Full M*topk deterministic route plan required")
            shape = experts.workspace_shapes(self.total, H, H, K, GLOBAL_E, E, None, self.activation)
            data = dict(mapping=mapping, experts=experts, plan=plan,
                packet=self.t.empty((self.total, self.layout.row_bytes), dtype=self.t.uint8, device=self.device),
                local_ids=self.t.empty((self.total, K), dtype=self.t.int32, device=self.device),
                local_weights=self.t.empty((self.total, K), dtype=self.t.float32, device=self.device),
                workspace13=self.t.empty(shape[0], dtype=self.t.bfloat16, device=self.device),
                workspace2=self.t.empty(shape[1], dtype=self.t.bfloat16, device=self.device),
                decoded=self.t.empty((self.total, H), dtype=self.t.bfloat16, device=self.device),
                q=self.t.empty((self.total, H), dtype=self.t.uint8, device=self.device),
                scales=self.t.empty((self.total, H // 32), dtype=self.t.uint8, device=self.device),
                weights=self.t.empty((self.total, K), dtype=self.t.float32, device=self.device),
                ids=self.t.empty((self.total, K), dtype=dtype, device=self.device),
                bf16_ids=self.t.empty((self.total, K), dtype=self.t.int32, device=self.device),
                bindings={}, outputs={}, scratches={})
            scratch_bytes = stack.vllm_b12x._b12x_scratch_nbytes(plan)
            pq, ps, pw, pi = self.layout.views(data["packet"])
            data["packet_fields"] = pq, ps, pw, pi
            for kind in ("native", "packet", "fp8"):
                scratch = self.t.empty((scratch_bytes,), dtype=self.t.uint8, device=self.device)
                output = self.t.empty((self.total, H), dtype=self.t.bfloat16, device=self.device)
                ids = data["local_ids"] if kind == "native" else pi if kind == "packet" else data["ids"]
                weights = data["local_weights"] if kind == "native" else pw if kind == "packet" else data["weights"]
                binding = stack.fused.bind(plan, scratch=scratch, a=data["decoded"], experts=prepared,
                    topk_weights=weights, topk_ids=ids, output=output, input_scales_static=True)
                if kind != "native":
                    binding = replace(binding, a=pq if kind == "packet" else data["q"])
                data["bindings"][kind] = binding
                data["outputs"][kind] = output
                data["scratches"][kind] = scratch
            data["outputs"]["bf16"] = self.t.empty((self.total, H), dtype=self.t.bfloat16, device=self.device)
            data["bf16_binding"] = stack.fused.bind(plan,
                scratch=stack.vllm_b12x._workspace_as_b12x_scratch(data["workspace2"], plan),
                a=data["decoded"], experts=prepared, topk_weights=data["weights"],
                topk_ids=data["bf16_ids"], output=data["outputs"]["bf16"], input_scales_static=True)
            self.lanes.append(data)
        self.isolation_witness = self.assert_isolated()
        self.t.cuda.synchronize()

    @contextmanager
    def context(self, lane):
        from vllm.v1.worker.workspace import use_workspace_lane
        with use_workspace_lane(lane), self.helper.sizes_context(self.rt, self.counts):
            yield

    def assert_isolated(self):
        records = []
        for lane, data in enumerate(self.lanes):
            fields = {key: data[key] for key in ("packet", "mapping", "decoded", "q", "scales", "ids", "bf16_ids", "weights", "workspace13", "workspace2")}
            for kind, binding in data["bindings"].items():
                for name in ("route_output", "materialized_intermediate", "token_map", "row_counts"):
                    value = getattr(binding, name)
                    if value is None:
                        raise RuntimeError("Missing actual binding workspace " + name)
                    fields[kind + "/" + name] = value
                fields[kind + "/scratch"] = data["scratches"][kind]
                fields[kind + "/output"] = data["outputs"][kind]
            fields["bf16/route_output"] = data["bf16_binding"].route_output
            fields["bf16/materialized_intermediate"] = data["bf16_binding"].materialized_intermediate
            fields["bf16/output"] = data["outputs"]["bf16"]
            records.append({name: storage_range(value) for name, value in fields.items()})
        for name, left in records[0].items():
            for other, right in records[1].items():
                if not disjoint(left, right):
                    raise AssertionError(("Lane storage aliases", name, other, left, right))
        # Within a lane each independent numerical path also needs a private arena.
        for data in self.lanes:
            bindings = [*data["bindings"].values(), data["bf16_binding"]]
            for index, a in enumerate(bindings):
                for b in bindings[index + 1:]:
                    if not disjoint(storage_range(a.route_output), storage_range(b.route_output)):
                        raise AssertionError("Candidate/oracle route buffers alias")
        return records

    def gather(self, lane, pattern):
        t = self.t
        a, weights, ids = inputs(t, self.device, self.counts, self.rt.rank, lane, pattern, self.dtype)
        self.compute.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(self.compute), self.context(lane):
            packet = self.s.producer.quantize_packet(a, weights, ids)
            gathered = self.group.all_gatherv(packet, dim=0, sizes=list(self.counts))
            # A separate real BF16+route AG proves packet fields and source rows.
            expected_a, expected_w, expected_i = self.group.all_gatherv([a, weights, ids], dim=0, sizes=list(self.counts))
            from source_quant import quantize
            source_q, source_s = quantize(a)
            gathered_q, gathered_s = self.group.all_gatherv([source_q, source_s], dim=0, sizes=list(self.counts))
        t.cuda.current_stream().wait_stream(self.compute)
        data = self.lanes[lane]
        data["packet"].copy_(gathered)
        q, scales, pw, pi = data["packet_fields"]
        if not t.equal(pw, expected_w) or not t.equal(pi, expected_i):
            raise AssertionError("Packet changed routing weight/ID bytes")
        if not t.equal(gathered_q, q) or not t.equal(gathered_s, scales):
            raise AssertionError("Actual separate source quantizer differs from packet/native quantizer")
        data["q"].copy_(gathered_q); data["scales"].copy_(gathered_s)
        data["weights"].copy_(pw); data["ids"].copy_(pi)
        data["bf16_ids"].copy_(pi)
        # E4M3 payload times power-of-two UE8M0 is exactly representable in BF16.
        factors = t.exp2(scales.float() - 127)
        factors = t.where(scales == 0, 0.0, factors)
        decoded = (q.contiguous().view(t.float8_e4m3fn).float().reshape(self.total, H // 32, 32) * factors.unsqueeze(-1)).reshape(self.total, H).to(t.bfloat16)
        from b12x._lib.intrinsics import quant_dequant_mxfp8_torch
        native_quantized = quant_dequant_mxfp8_torch(expected_a).to(t.bfloat16)
        if not t.equal(decoded, native_quantized):
            raise AssertionError("Packet payload/scales differ from native MXFP8 source quantization")
        data["decoded"].copy_(decoded)
        self.s.adapter.remap_routes_into(data["ids"], data["weights"], data["mapping"],
            data["local_ids"], data["local_weights"], E)
        t.cuda.synchronize()

    def operator(self, kind, lane):
        t, data = self.t, self.lanes[lane]
        # Explicit admission order: never launch two cooperative persistent grids.
        if self.last_compute is not None:
            self.compute.wait_event(self.last_compute)
        binding = data["bf16_binding"] if kind == "bf16" else data["bindings"][kind]
        binding.route_output.fill_(float("nan"))
        with self.context(lane):
            if kind == "native":
                self.s.oracle(binding=binding)
            elif kind == "packet":
                self.s.packet.run_prequant(binding=binding,
                    task3_input_scales=data["packet_fields"][1], task3_expert_map=data["mapping"])
            elif kind == "fp8":
                self.s.fp8.run_prequant(binding=binding,
                    task3_input_scales=data["scales"], task3_expert_map=data["mapping"])
            elif kind == "bf16":
                empty = t.empty(0, dtype=t.uint8, device=self.device)
                data["experts"].apply(data["outputs"][kind], data["decoded"], empty, empty,
                    data["weights"], data["bf16_ids"], self.activation, GLOBAL_E, data["mapping"],
                    None, None, data["workspace13"], data["workspace2"], None, False)
            else:
                raise ValueError(kind)
        self.last_compute = t.cuda.Event()
        self.last_compute.record(self.compute)
        return data["outputs"][kind], binding.route_output

    def compare_and_rs(self, stage, kinds, outputs):
        t = self.t
        metrics_by_lane = []
        for lane in (0, 1):
            data = self.lanes[lane]
            valid = (data["ids"] >= 0) & (data["ids"] < GLOBAL_E)
            safe = data["ids"].long().clamp(0, GLOBAL_E - 1)
            local = valid & (data["mapping"][safe] >= 0)
            results = {}
            for kind in kinds:
                output, route = outputs[kind][lane]
                route = route.reshape(self.total, K, H)
                if bool(t.count_nonzero(route[~local])):
                    raise AssertionError(("Unwritten route slot survived poison/clear", kind, lane))
                results[kind] = {
                    "route": checked(metrics(t, outputs["native"][lane][1], route)),
                    "partial": checked(metrics(t, outputs["native"][lane][0], output)),
                }
            scattered = {}
            # Actual native BF16 RS. No float32 substitute, cache, or bypass.
            for kind in kinds:
                with self.context(lane):
                    scattered[kind] = self.group.reduce_scatterv(outputs[kind][lane][0],
                        dim=0, sizes=list(self.counts))
            t.cuda.synchronize()
            for kind in kinds:
                results[kind]["bf16_rs"] = checked(metrics(t, scattered["native"], scattered[kind]))
            metrics_by_lane.append(results)
        self.ev.emit("case_pass", stage=stage, counts=self.counts, id_dtype=str(self.dtype),
            numerical=metrics_by_lane, missing_route_slots_zero=True,
            lanes_private=True, expert_regions="serialized_by_stream_and_event")
        return metrics_by_lane

    def snapshot(self, kinds):
        with self.t.cuda.stream(self.compute):
            return {kind: [(out.clone(), route.clone()) for out, route in
                    [self.operator(kind, lane) for lane in (1, 0)][::-1]] for kind in kinds}

    def run(self, graph):
        kinds = ("native", "packet", "fp8", "bf16") if sum(self.counts) in (128,192,256,384,512) else ("native", "fp8", "bf16")
        first = None
        records = []
        for step, pattern in enumerate(("A", "B", "A")):
            for lane in (0, 1):
                self.gather(lane, pattern)
            outputs = self.snapshot(kinds)
            self.t.cuda.synchronize()
            records.append(self.compare_and_rs(f"eager/{step}/{pattern}", kinds, outputs))
            if step == 0:
                first = outputs
            if step == 2:
                for kind in kinds:
                    for lane in (0, 1):
                        if not self.t.equal(first[kind][lane][0], outputs[kind][lane][0]):
                            raise AssertionError(("Deterministic A/B/A differs", kind, lane))
        if graph:
            graphs = {}
            # Native and all three exact candidates were already eagerly warmed.
            self.t.cuda.synchronize()
            for kind in kinds:
                for lane in (0, 1):
                    self.last_compute = None
                    captured = self.t.cuda.CUDAGraph()
                    with self.t.cuda.graph(captured, stream=self.compute):
                        self.operator(kind, lane)
                    graphs[kind, lane] = captured
            for step, pattern in enumerate(("A", "B", "A")):
                for lane in (0, 1):
                    self.gather(lane, pattern)
                outputs = {kind: [None, None] for kind in kinds}
                for kind in kinds:
                    for lane in (1, 0):
                        with self.t.cuda.stream(self.compute):
                            graphs[kind, lane].replay()
                            data = self.lanes[lane]
                            binding = data["bf16_binding"] if kind == "bf16" else data["bindings"][kind]
                            outputs[kind][lane] = data["outputs"][kind].clone(), binding.route_output.clone()
                self.t.cuda.synchronize()
                records.append(self.compare_and_rs(f"operator_graph/{step}/{pattern}", kinds, outputs))
                if pattern == "A":
                    for kind in kinds:
                        for lane in (0, 1):
                            if not self.t.equal(first[kind][lane][0], outputs[kind][lane][0]):
                                raise AssertionError(("Changed-input graph A differs from eager A", kind, lane))
        return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-gpu", action="store_true")
    p.add_argument("--cpu-check", action="store_true")
    p.add_argument("--sizes", default="0,7,31,128")
    p.add_argument("--operator-graph", action="store_true")
    p.add_argument("--timeout-seconds", type=int, default=900)
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args()
    matrix = sizes_matrix(args.sizes)
    if not args.run_gpu or args.cpu_check:
        import ast
        for path in ROOT.rglob("*.py"):
            ast.parse(path.read_text(), filename=str(path))
        assert "torch" not in sys.modules
        print(json.dumps(dict(status="CPU_source_check_passed", gpu_executed=False,
            counts=matrix, numerical_limits=dict(max_relative_l2=MAX_L2, min_cosine=MIN_COSINE))))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "4,5,6,7" or int(os.environ.get("WORLD_SIZE", 0)) != 4 or int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != 4:
        raise RuntimeError("Requires one torchrun node with four ranks and exact physical GPU4,5,6,7")
    if args.output_dir is None or not 60 <= args.timeout_seconds <= 3600:
        raise ValueError("Explicit new output directory and 60..3600 seconds watchdog required")
    import bootstrap
    package_sha = bootstrap.verify()
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    ev = Evidence(args.output_dir, rank)
    # Every rank gets a private compiler/cache/artifact domain.
    rank_cache = args.output_dir / f"rank{rank}-cache"
    for key, subdirectory in (("TMPDIR", "tmp"), ("B12X_COMPILE_CACHE_DIR", "b12x"),
            ("CUTE_DSL_CACHE_DIR", "cute"), ("CUTE_DSL_DUMP_DIR", "artifacts"),
            ("CUDA_CACHE_PATH", "cuda"), ("TRITON_CACHE_DIR", "triton")):
        path = rank_cache / subdirectory
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    def expire():
        ev.emit("failure", reason="wall_watchdog_timeout", seconds=args.timeout_seconds)
        os._exit(124)
    timer = threading.Timer(args.timeout_seconds, expire)
    timer.daemon = True; timer.start()
    runtime = None
    try:
        import runtime_helper as helper
        runtime = helper.import_runtime(args, rank, local_rank)
        t = runtime.torch
        with runtime.set_current_vllm_config(runtime.config):
            runtime.init_distributed_environment(world_size=4, rank=rank, local_rank=local_rank,
                timeout=timedelta(seconds=min(args.timeout_seconds, 300)))
            runtime.initialize_model_parallel(backend="nccl")
            runtime.current_stream()
            from vllm.v1.worker.workspace import init_workspace_manager
            init_workspace_manager(t.device("cuda", local_rank), num_ubatches=1, num_lanes=2)
            stack = bootstrap.compose()
            prepared = make_weights(t, stack.fused, t.device("cuda", local_rank), rank)
            ev.emit("initialized", package_sha256=package_sha, source_witness=stack.witness,
                geometry=dict(global_experts=GLOBAL_E, local_experts=E, hidden=H, intermediate=I, topk=K),
                tolerance=dict(relative_l2=MAX_L2, cosine=MIN_COSINE),
                scope="operator gate; two private lanes; serialized resident compute; actual eager packet AG/BF16 RS")
            cases = []
            with t.inference_mode():
                for counts in matrix:
                    for dtype in (t.int32, t.int64):
                        case = Case(runtime, stack, helper, counts, dtype, prepared, ev)
                        ev.emit("lane_storage", counts=counts, id_dtype=str(dtype),
                            ranges=case.isolation_witness, full_route_bytes_per_lane=sum(counts)*K*H*2)
                        try:
                            checks = case.run(args.operator_graph)
                        except BaseException:
                            failure = args.output_dir / f"failed-rank{rank}-case{len(cases)}.pt"
                            # Keep real failing packet/routes/output tensors, not only
                            # aggregate metrics. Watchdog bounds even a failed-device dump.
                            t.save({"counts": counts, "id_dtype": str(dtype), "lanes": [
                                {"packet": lane["packet"], "map": lane["mapping"],
                                 "outputs": lane["outputs"], "route_output": {
                                     **{kind: binding.route_output for kind, binding in lane["bindings"].items()},
                                     "bf16": lane["bf16_binding"].route_output}}
                                for lane in case.lanes]}, failure)
                            ev.emit("raw_failure_saved", path=str(failure))
                            raise
                        cases.append(dict(counts=counts, id_dtype=str(dtype), checks=checks))
                        t.cuda.synchronize()
                        del case
                        runtime.dist.barrier(group=runtime.get_dp_group().cpu_group)
            if {row["path"] for row in stack.compile_witness} != {"packet", "fp8", "bf16"}:
                raise RuntimeError("Not all three actual deterministic consumer compilation closures observed")
            ev.emit("compile_witness", entries=stack.compile_witness)
            receipts = [None] * 4
            runtime.dist.all_gather_object(receipts, dict(rank=rank, passed=True, cases=cases,
                compile_witness=stack.compile_witness), group=runtime.get_dp_group().cpu_group)
            if rank == 0:
                (args.output_dir / "summary.json").write_text(json.dumps(dict(
                    status="four_rank_two_private_lane_operator_gate_passed", package_sha256=package_sha,
                    physical_gpus=[4,5,6,7], scope="bounded synthetic operator gate only",
                    full_model_qualified=False, concurrent_resident_compute_qualified=False,
                    graph_collectives_qualified=False, formal_score=None,
                    records_by_rank=receipts), indent=2) + "\n")
            ev.emit("complete", status="pass")
    except BaseException:
        ev.emit("failure", traceback=traceback.format_exc())
        # Preserve all failures; torchrun terminates peers, watchdog bounds hangs.
        raise
    finally:
        timer.cancel()


if __name__ == "__main__":
    main()
