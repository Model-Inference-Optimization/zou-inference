"""Vector producer packet chain gate with existing exact transport and project numerics.

GPU execution requires --run-gpu, coordinator scheduling and four assigned GPUs.
Two execution lanes are exercised; native DBO threads and overlapped CUDA Graph
communication are NOT covered by this isolated same-stream graph gate.
"""
from __future__ import annotations
import argparse, ast, gc, hashlib, itertools, json, os, sys, traceback
from datetime import timedelta
from pathlib import Path
HERE = Path(__file__).resolve().parent
PATCHES = HERE.parent
FP8 = PATCHES / "agrs_fp8_research"
sys.path.insert(0, str(PATCHES))
from packed_fp8_transport_research.fused import gpu_chain_gate as old
from packed_fp8_transport_research.fused.chain_contracts import bit_exact, sizes_matrix
from packed_fp8_transport_research.fused.packet_layout import PacketLayout, validate_views
from packed_fp8_transport_research.fused.project_gate_contracts import (
    PROJECT_LIMITS, THRESHOLD_SOURCE, numerical, one_active_recipe,
    padding_ranges, byte_accounting, noise_summary, validate_complete)

class GateChain(old.Chain):
    """Collect packet references for post-synchronization exact inspection."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Native int64 normalization allocates; preallocate outside capture.
        # Separate lane/domain destinations retain changed graph input IDs.
        self._native_id_buffers = {
            domain: [self.t.empty((sum(self.counts), 6), dtype=self.t.int32,
                                 device=self.mapping.device) for _ in range(2)]
            for domain in ("eager", "graph")
        } if self.id_dtype == self.t.int64 else None

    def expert(self, kind, lane, result):
        if kind == "fused":
            self._gate_packets[lane] = result
            return super().expert(kind, lane, result)
        if self._native_id_buffers is None:
            return super().expert(kind, lane, result)
        # Original gathered int64 fields are still bit-exact checked.
        q, scales, weights, ids = self.fields(kind, result)
        domain = "graph" if self.t.cuda.is_current_stream_capturing() else "eager"
        normalized = self._native_id_buffers[domain][lane]
        normalized.copy_(ids)
        self._gate_native_ids[lane] = normalized
        b = self.buffers[kind][lane]
        partial = self.pf.allocate_fused_expert_output(
            (sum(self.counts), 4096), self.t.bfloat16, self.mapping.device, self.reducer)
        if partial is None:
            raise AssertionError("Native adapter lost qualified combine storage")
        self.experts.apply(partial, q, self.empty, self.empty, weights, normalized,
                           self.activation, 256, self.mapping, scales, None,
                           b.workspace13, b.workspace2, None, False)
        return partial

    def run(self, kind, inputs):
        self._gate_packets = {}
        self._gate_native_ids = {}
        out = super().run(kind, inputs)
        out["native_normalized_ids"] = [self._gate_native_ids[i] for i in (0, 1)] if self._gate_native_ids else None
        out["packets"] = [self._gate_packets[i] for i in (0, 1)] if kind == "fused" else None
        out["workspace_ptrs"] = [
            {name: getattr(b, name).data_ptr() for name in ("workspace13", "workspace2")
             if getattr(b, name).numel()}
            for b in self.buffers[kind]]
        for name in ("workspace13", "workspace2"):
            pointers = [v[name] for v in out["workspace_ptrs"] if name in v]
            if len(pointers) != len(set(pointers)):
                raise AssertionError("simultaneous execution lane workspace aliases")
        return out

def make_inputs(base, t, device, counts, rank, seed, route, id_dtype):
    inputs = old.make_inputs(base, t, device, counts, rank, seed,
                             "random" if route == "one_active" else route, id_dtype)
    if route == "one_active":
        for lane, (_, weights, ids) in enumerate(inputs):
            route_ids, route_weights, _ = one_active_recipe(counts[rank], rank, seed, lane)
            ids.copy_(t.tensor(route_ids, dtype=id_dtype, device=device).reshape(-1, 6))
            weights.copy_(t.tensor(route_weights, dtype=t.float32, device=device).reshape(-1, 6))
    return inputs

def copy_inputs(inputs, fresh):
    before = [[v.data_ptr() for v in lane] for lane in inputs]
    for dest, src in zip(inputs, fresh):
        for a, b in zip(dest, src): a.copy_(b)
    if before != [[v.data_ptr() for v in lane] for lane in inputs]:
        raise AssertionError("graph input pointer changed")

def expected_fields(rt, chain, inputs):
    """Independent source quant plus explicit rank-order CPU concatenation."""
    t = rt.torch
    local = []
    for a, weights, ids in inputs:
        q, scales = chain.source_quant.quantize(a)
        t.cuda.synchronize()
        local.append(tuple(v.detach().contiguous().to(device="cpu", copy=True)
                           for v in (q, scales, weights, ids)))
    gathered = [None] * 4
    rt.dist.all_gather_object(gathered, local, group=rt.get_dp_group().cpu_group)
    expected = [tuple(t.cat([gathered[r][lane][field] for r in range(4)], dim=0)
                      for field in range(4)) for lane in (0, 1)]
    for lane in (0, 1):
        if expected[lane][0].shape[0] != sum(chain.counts):
            raise AssertionError("wrong DP concatenation length")
    return expected

def snapshot(t, result, layout, expected, rank, route):
    """Copy immediately to CPU so later graph/eager runs cannot erase evidence."""
    t.cuda.synchronize()
    out = {key: [v.detach().contiguous().to(device="cpu", copy=True) for v in result[key]]
           for key in ("partial", "output")}
    out["fields"] = [tuple(v.detach().contiguous().to(device="cpu", copy=True) for v in lane)
                     for lane in result["fields"]]
    out["partial_ptrs"] = result["partial_ptrs"]
    out["packet_ptrs"] = result["packet_ptrs"]
    out["workspace_ptrs"] = result["workspace_ptrs"]
    normalized = result.get("native_normalized_ids")
    out["native_normalized_ids"] = (
        [v.detach().contiguous().to(device="cpu", copy=True) for v in normalized]
        if normalized is not None else None)
    for lane in (0, 1):
        if out["native_normalized_ids"] is not None:
            raw_ids = out["fields"][lane][3]
            ready_ids = out["native_normalized_ids"][lane]
            if (raw_ids.dtype != t.int64 or ready_ids.dtype != t.int32
                    or not t.equal(ready_ids.to(t.int64), raw_ids)):
                raise AssertionError("Native int32 conversion changed int64 IDs")
        for actual, reference in zip(out["fields"][lane], expected[lane]):
            bit_exact(t, reference, actual)
        if result["packets"] is not None:
            packet = result["packets"][lane]
            validate_views(*result["fields"][lane], require_cuda=True)
            if packet.data_ptr() != result["fields"][lane][0].data_ptr():
                raise AssertionError("payload does not reference gathered packet")
            host_packet = packet.detach().to(device="cpu", copy=True)
            for start, end in padding_ranges(layout):
                if t.count_nonzero(host_packet[:, start:end]).item():
                    raise AssertionError("packet padding not initialized to zero")
        if route == "rank0_only" and rank != 0:
            if t.count_nonzero(out["partial"][lane]).item():
                raise AssertionError("nonowner rank produced nonzero partial")
        if route == "one_active":
            _, _, weights, ids = out["fields"][lane]
            active = weights == 1
            if not bool((active.sum(1) == 1).all()) or t.count_nonzero(weights[~active]).item():
                raise AssertionError("controlled routing lost one active slot")
            owner = ids[active].remainder(4)
            if t.count_nonzero(out["partial"][lane][owner != rank]).item():
                raise AssertionError("per-row nonowner partial is not zero")
    return out

def check_pair(t, left, right):
    lanes = []
    for lane in (0, 1):
        for a, b in zip(left["fields"][lane], right["fields"][lane]): bit_exact(t, a, b)
        lanes.append({"fields_bit_exact": True,
                      "partial": numerical(t, left["partial"][lane], right["partial"][lane]),
                      "rs_output": numerical(t, left["output"][lane], right["output"][lane])})
    return lanes

def compare_repeats(t, snapshots):
    comparisons = []
    for kind, label in (("contiguous", "native_self"), ("fused", "candidate_self")):
        for i, j in itertools.combinations(range(len(snapshots[kind])), 2):
            comparisons.append({"kind": label, "repeats": [i, j],
                                "lanes": check_pair(t, snapshots[kind][i], snapshots[kind][j])})
    for i, left in enumerate(snapshots["contiguous"]):
        for j, right in enumerate(snapshots["fused"]):
            comparisons.append({"kind": "cross_path", "repeats": [i, j],
                                "lanes": check_pair(t, left, right)})
    centroids = []
    for lane in (0, 1):
        row = {}
        for key in ("partial", "output"):
            means = [t.stack([sample[key][lane].float() for sample in snapshots[kind]]).mean(0)
                     for kind in ("contiguous", "fused")]
            row[key] = numerical(t, *means)
        centroids.append(row)
    return {"comparisons": comparisons, "noise": noise_summary(comparisons),
            "repeat_centroid_diagnostic": centroids,
            "numerical_limits_unchanged": PROJECT_LIMITS, "noise_review_required": True}

def pointer_signature(result):
    return {"partial": result["partial_ptrs"], "packet": result["packet_ptrs"],
            "fields": [[x.data_ptr() for x in lane] for lane in result["fields"]],
            "output": [x.data_ptr() for x in result["output"]],
            "native_normalized_ids": [x.data_ptr() for x in result["native_normalized_ids"]] if result.get("native_normalized_ids") is not None else None}

def assert_order(rt, ev, helper, schedule):
    schedules = [None] * 4
    rt.dist.all_gather_object(schedules, schedule, group=rt.get_dp_group().cpu_group)
    helper.coordinated_check(rt, ev, "rank-identical-collective-order",
                             lambda: None if all(v == schedule for v in schedules)
                             else (_ for _ in ()).throw(AssertionError(schedules)))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-gpu", action="store_true")
    p.add_argument("--cpu-check", action="store_true")
    p.add_argument("--sizes", default="32,32,32,32;64,64,64,64;96,96,96,96;128,128,128,128;3,17,65,0;0,3,17,65")
    p.add_argument("--routes", default="random,rotating,rank0_only,one_active")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--input-groups", type=int, default=2)
    p.add_argument("--timeout-seconds", type=int, default=180)
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args()
    matrix = sizes_matrix(args.sizes)
    routes = tuple(args.routes.split(","))
    if len(set(routes)) != len(routes) or not set(routes) <= {"random", "rotating", "rank0_only", "one_active"}:
        raise ValueError("invalid or duplicate route set")
    if args.repeats < 3 or args.input_groups < 2:
        raise ValueError("at least three self-repeats and two changed-input groups required")
    if args.cpu_check or not args.run_gpu:
        for name in ("chain_gpu.py",):
            ast.parse((HERE / name).read_text())
        if "torch" in sys.modules: raise AssertionError("CPU shape check imported torch")
        print(json.dumps({"status": "project_gate_CPU_shape_check_only", "GPU_executed": False,
                          "sizes": matrix, "routes": routes, "limits": PROJECT_LIMITS,
                          "GPU_operator_qualified": False}))
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "4,5,6,7" or int(os.environ.get("WORLD_SIZE", "0")) != 4 or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != 4:
        raise RuntimeError("Requires coordinator-owned GPUs 4–7 and four local torchrun ranks")
    if os.environ.get("TRITON_INTERPRET") == "1": raise RuntimeError("real compiled kernels required")
    if args.output_dir is None or not args.output_dir.resolve().is_relative_to(HERE):
        raise ValueError("fresh evidence directory must be inside fused candidate")
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    base = old.load_base()
    ev = base.Evidence(args.output_dir, rank)
    helper = base.import_helpers()
    rt = None
    try:
        sys.path[:0] = [str(FP8), str(PATCHES / "b12x_research"),
                       str(PATCHES / "b12x_research/fusion_research"),
                       str(PATCHES / "b12x_research/planner_research")]
        rt = helper.import_runtime(args, rank, local_rank)
        t = rt.torch
        device = t.device("cuda", local_rank)
        with rt.set_current_vllm_config(rt.config):
            rt.init_distributed_environment(world_size=4, rank=rank, local_rank=local_rank,
                                            timeout=timedelta(seconds=args.timeout_seconds))
            rt.initialize_model_parallel(backend="nccl"); rt.current_stream()
            from vllm.v1.worker.workspace import init_workspace_manager
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation
            from b12x.moe import fused_moe
            init_workspace_manager(device, num_ubatches=1, num_lanes=2)
            overlay = helper.load_overlay(); overlay.install()
            import b12x_ep_adapter_v2 as adapter
            import ownership_planner, fusion_entry, task3_b12x_global_model_integration, entry, source_quant
            from task4_packet_vector import producer
            from packed_fp8_transport_research.fused import consumer_entry as consumer
            os.environ.update(TASK3_ENABLE_B12X_EP_RESEARCH="1", TASK3_B12X_EP_FUSED_MAP="1", TASK3_AGRS_FP8_RESEARCH="1")
            adapter.install()
            ownership_planner.install_on_expert_class(adapter.Task3B12xEPExpertsV2, global_experts=256, strategy="ownership")
            task3_b12x_global_model_integration.install(); entry.install()
            prepared = base.make_weights(t, fused_moe, device, rank)
            mapping = t.full((256,), -1, dtype=t.int32, device=device)
            mapping[t.arange(rank, 256, 4, device=device)] = t.arange(64, dtype=t.int32, device=device)
            experts = adapter.make_numerical_test_experts(prepared, mapping, topk=6)
            experts.__class__ = entry.experts_class()
            from types import SimpleNamespace
            from materialized_fc1_regquant_20261115.integration import install_factory
            fc1_state=install_factory(SimpleNamespace(model_runner=SimpleNamespace(model=None,cudagraph_manager=None)))
            pf = rt.MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=4)
            reducer = rt.TopKWeightAndReduceNoOP()
            activation = MoEActivation.SILU
            from task4_packet_vector.integration import verify_sources
            manifest = old.source_manifest()
            manifest.update({str((HERE/rel).resolve()) if not Path(rel).is_absolute() else rel:sha for rel,sha in verify_sources()["sources"].items()})
            manifest[str(Path(__file__).resolve())]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            ev.emit("initialized", source_manifest=manifest, project_limits=PROJECT_LIMITS,
                    threshold_source=THRESHOLD_SOURCE, old_failures_preserved=True,
                    geometry={"H": 4096, "I": 2048, "global_E": 256, "local_E": 64, "topk": 6},
                    no_service_management=True, native_DBO_threads_tested=False,
                    captured_communication="same stream; not graph overlap transport",
                    native_int64_graph_adapter="preallocated lane/domain int32 destination + captured copy; original int64 fields bit-exact checked; no performance claim")
            records, expected_keys, schedule = [], [], []
            def coordinated(stage, fn): return helper.coordinated_check(rt, ev, stage, fn)
            for case_index, counts in enumerate(matrix):
                for id_dtype in (t.int32, t.int64):
                    case_key = f"{counts}/{id_dtype}"
                    expected_keys.append(case_key)
                    chain = GateChain(rt, helper, overlay, entry, source_quant, producer, consumer,
                                      PacketLayout, experts, pf, prepared, mapping, reducer, activation, counts, id_dtype)
                    inputs = make_inputs(base, t, device, counts, rank, 1000 + case_index * 113, "random", id_dtype)
                    source_quant.warmup(); producer.warmup(4096, 6, chain.layout.id_bytes)
                    eager_ptrs = {}
                    case_groups = []
                    with t.inference_mode():
                        warm_expected = expected_fields(rt, chain, inputs)
                        schedule.append([case_key, "warm_expected_rank_concat"])
                        for kind in ("contiguous", "fused"):
                            warm = chain.run(kind, inputs)
                            coordinated(f"{case_key}/warm/{kind}",
                                        lambda: snapshot(t, warm, chain.layout, warm_expected, rank, "random"))
                            eager_ptrs[kind] = warm["partial_ptrs"]
                            schedule.append([case_key, "warm", kind])
                        del warm, warm_expected
                        graphs, captured, graph_pointers = {}, {}, {}
                        for kind in ("contiguous", "fused"):
                            before = chain.async_enqueues
                            graph = t.cuda.CUDAGraph()
                            with t.cuda.graph(graph, stream=rt.current_stream()):
                                captured[kind] = chain.run(kind, inputs)
                            if chain.async_enqueues != before: raise AssertionError("eager receipt entered graph capture")
                            graph_pointers[kind] = pointer_signature(captured[kind])
                            if set(captured[kind]["partial_ptrs"]) & set(eager_ptrs[kind]):
                                raise AssertionError("captured combine storage aliases eager domain")
                            graphs[kind] = graph
                            schedule.append([case_key, "capture", kind])
                        for group in range(args.input_groups):
                            for route_index, route in enumerate(routes):
                                seed = 5000 + case_index * 1000 + group * 137 + route_index * 31
                                fresh = make_inputs(base, t, device, counts, rank, seed, route, id_dtype)
                                copy_inputs(inputs, fresh)
                                expected = expected_fields(rt, chain, inputs)
                                schedule.append([case_key, group, route, "expected_rank_concat"])
                                mode_snapshots = {}
                                checks = {}
                                for mode in ("eager", "graph"):
                                    samples = {"contiguous": [], "fused": []}
                                    for repeat in range(args.repeats):
                                        order = ("contiguous", "fused") if repeat % 2 == 0 else ("fused", "contiguous")
                                        for kind in order:
                                            if mode == "eager":
                                                result = chain.run(kind, inputs)
                                                if set(result["partial_ptrs"]) & set(captured[kind]["partial_ptrs"]):
                                                    raise AssertionError("eager write aliases captured combine storage")
                                            else:
                                                graphs[kind].replay()
                                                result = captured[kind]
                                                if pointer_signature(result) != graph_pointers[kind]:
                                                    raise AssertionError("graph output pointers changed")
                                            label = f"{case_key}/{group}/{route}/{mode}/{repeat}/{kind}"
                                            sample = coordinated(label + "/exact",
                                                lambda: snapshot(t, result, chain.layout, expected, rank, route))
                                            samples[kind].append(sample)
                                            schedule.append([case_key, group, route, mode, repeat, kind])
                                    checks[mode] = coordinated(f"{case_key}/{group}/{route}/{mode}/numerics",
                                                               lambda: compare_repeats(t, samples))
                                    mode_snapshots[mode] = samples
                                lifecycle = []
                                # Eager-between-graph writes, followed by graph replay.
                                for kind in ("contiguous", "fused"):
                                    result = chain.run(kind, inputs)
                                    eager = coordinated(f"{case_key}/{group}/{route}/{kind}/interleaved-eager",
                                        lambda: snapshot(t, result, chain.layout, expected, rank, route))
                                    graphs[kind].replay()
                                    graph_sample = coordinated(f"{case_key}/{group}/{route}/{kind}/replay-after-eager",
                                        lambda: snapshot(t, captured[kind], chain.layout, expected, rank, route))
                                    schedule.append([case_key, group, route, "graph-eager-graph", kind])
                                    comparisons = [
                                        {"kind": "graph_eager", "path": kind, "baseline_repeat": i,
                                         "lanes": coordinated(f"{case_key}/{group}/{route}/{kind}/lifecycle/{i}",
                                                              lambda i=i: check_pair(t, reference, graph_sample))}
                                        for i, reference in enumerate(mode_snapshots["eager"][kind])]
                                    comparisons.append({"kind": "graph_eager", "path": kind, "baseline_repeat": "interleaved",
                                                        "lanes": coordinated(f"{case_key}/{group}/{route}/{kind}/lifecycle/interleaved",
                                                                             lambda: check_pair(t, eager, graph_sample))})
                                    lifecycle.extend(comparisons)
                                group_record = {"group": group, "route": route, "seed": seed,
                                                "checks": checks, "graph_eager": lifecycle}
                                ev.emit("input_group_pass", case_key=case_key, **group_record)
                                case_groups.append(group_record)
                                del mode_snapshots, samples, expected, fresh
                        record = {"case_key": case_key, "rank": rank, "checks_passed": True,
                                  "counts": counts, "id_dtype": str(id_dtype), "groups": case_groups,
                                  "packet_bytes": byte_accounting(chain.layout),
                                  "graph_ptrs": graph_pointers, "initial_eager_partial_ptrs": eager_ptrs,
                                  "reverse_receivers": [1, 0], "no_service_changes": True}
                        records.append(record); ev.emit("case_pass", **record)
                    del captured, graphs, chain, inputs
                    gc.collect()
                    rt.dist.barrier(group=rt.get_dp_group().cpu_group)
            assert_order(rt, ev, helper, schedule)
            gathered = [None] * 4
            rt.dist.all_gather_object(gathered, records, group=rt.get_dp_group().cpu_group)
            coordinated("complete_coverage", lambda: validate_complete(gathered, expected_keys))
            if rank == 0:
                summary = {"status": "exact_transport_and_project_numerics_passed_pending_noise_review",
                           "source_manifest": manifest, "project_limits": PROJECT_LIMITS,
                           "threshold_source": THRESHOLD_SOURCE, "records_by_rank": gathered,
                           "rank_identical_collective_order": True, "noise_review_required": True,
                           "GPU_operator_qualified": False, "native_DBO_threads_qualified": False,
                           "graph_overlap_transport_qualified": False, "full_model_qualified": False,
                           "throughput_result": None, "original_strict_failures_preserved": True}
                with (args.output_dir / "project-gate-summary.json").open("x") as handle:
                    json.dump(summary, handle, indent=2)
            ev.emit("complete", status="checks_passed_pending_noise_review")
    except BaseException:
        ev.emit("failure", traceback=traceback.format_exc()); raise
    finally:
        if rt is not None: rt.destroy_model_parallel(); rt.destroy_distributed_environment()
        ev.handle.close()

if __name__ == "__main__": main()
