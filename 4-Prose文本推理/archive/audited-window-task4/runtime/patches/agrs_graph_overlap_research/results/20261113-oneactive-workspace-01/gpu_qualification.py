"""Actual four-rank DBO CUDA Graph gate for task3 graph_overlap.

Uses real ModularKernel callbacks, AgRs collectives, source MXFP8 quantization
and B12X/PrequantExperts on synthetic official-format expert weights. No model
weights are read. --cpu-check imports neither torch nor vLLM. GPU execution
requires an idle coordinated allocation, explicit --run-gpu, and the launcher.
"""
from __future__ import annotations
import argparse
import ast
from datetime import timedelta
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from types import MethodType, SimpleNamespace as NS

ROOT = Path(__file__).resolve().parent
FP8_ROOT = ROOT.parent / "agrs_fp8_research"
DEFAULT_SIZES = "32,32,32,32;128,128,128,128;3,17,65,0;1,0,3,0"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_sizes(text):
    result = [tuple(int(n) for n in item.split(",")) for item in text.split(";")]
    if any(len(c) != 4 or min(c) < 0 or sum(c) == 0 for c in result):
        raise ValueError("Require four nonnegative rank sizes and positive total")
    return result


def make_case_inputs(base, torch, device, counts, rank, seed, route_mode):
    a, weights, ids = base.make_inputs(torch, device, counts, rank, seed)
    if route_mode == "one_active":
        # Keep actual topk=6/kernel geometry. Exactly one nonzero contribution
        # per token removes atomic accumulation-order ambiguity and RS rounding.
        rows = torch.arange(counts[rank], dtype=torch.int32, device=device)
        active = (rows * 17 + rank * 29 + seed) % 256
        offsets = torch.arange(6, dtype=torch.int32, device=device) * 37
        ids.copy_((active[:, None] + offsets[None, :]) % 256)
        weights.zero_()
        weights[:, 0] = 1.0
    return a, weights, ids


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu-check", action="store_true")
    p.add_argument("--run-gpu", action="store_true")
    p.add_argument("--sizes", default=DEFAULT_SIZES)
    p.add_argument("--route-mode", choices=("random","one_active"), default="one_active")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--graph-replays", type=int, default=5)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--workspace-lanes", default="0,1")
    p.add_argument("--timeout-seconds", type=int, default=180)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--diagnose-only", action="store_true", help="Record sync/graph self-repeat and per-layer partial drift; never mark qualification passed")
    p.add_argument("--diagnose-rounds", type=int, default=3)
    p.add_argument("--output-dir", type=Path)
    return p


def validate(args):
    args.matrix = parse_sizes(args.sizes)
    args.lanes = [int(n) for n in args.workspace_lanes.split(",")]
    if not args.lanes or not set(args.lanes) <= {0, 1}:
        raise ValueError("workspace lanes must be selected from 0,1")
    if min(args.warmup, args.graph_replays, args.layers, args.timeout_seconds, args.diagnose_rounds) < 1:
        raise ValueError("Positive iteration counts and timeout required")


def cpu_check(args):
    validate(args)
    for file in ROOT.glob("*.py"):
        ast.parse(file.read_text(), filename=str(file))
    assert "torch" not in sys.modules
    print(json.dumps({"status": "cpu_script_check_passed", "gpu_initialized": False,
        "rank_size_matrix": args.matrix, "route_mode": args.route_mode,
        "workspace_lanes": args.lanes,
        "microbatch_layers": [args.layers, args.layers + 1],
        "actual_chain": "ModularKernel -> candidate GraphOverlap -> AgRs -> real B12X -> BF16 RS",
        "diagnose_only": args.diagnose_only, "gpu_qualification": "pending"}))


class Transport:
    def __init__(self, rt):
        self.rt = rt
        self.phase = "setup"
        self.items = []
        self.lock = threading.Lock()

    def start(self, phase):
        self.phase, self.items = phase, []

    def add(self, operation, **fields):
        with self.lock:
            self.items.append(dict(phase=self.phase, operation=operation,
                stream=int(self.rt.current_stream().cuda_stream),
                capturing=self.rt.torch.cuda.is_current_stream_capturing(),
                ubatch=self.rt.ubatching.dbo_current_ubatch_id(), **fields))

    def wrap_dispatch(self, native):
        def dispatch(a, weights, ids, *args, **kwargs):
            tensors = [a, weights, ids, *(kwargs.get("extra_tensors") or [])]
            self.add("AG", dtypes=[str(x.dtype) for x in tensors],
                shapes=[list(x.shape) for x in tensors],
                bytes=[x.numel() * x.element_size() for x in tensors])
            return native(a, weights, ids, *args, **kwargs)
        return dispatch

    def wrap_combine(self, native):
        def combine(a, out, *args, **kwargs):
            self.add("RS", input_dtype=str(a.dtype), output_dtype=str(out.dtype),
                input_shape=list(a.shape), output_shape=list(out.shape))
            return native(a, out, *args, **kwargs)
        return combine


def main():
    args = parser().parse_args()
    if args.cpu_check:
        cpu_check(args)
        return
    validate(args)
    if not args.run_gpu or os.environ.get("CUDA_VISIBLE_DEVICES") != "4,5,6,7":
        raise SystemExit("Require --run-gpu and CUDA_VISIBLE_DEVICES=4,5,6,7")
    if int(os.environ.get("WORLD_SIZE", "0")) != 4 or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != 4:
        raise SystemExit("Require single-node torchrun --nproc-per-node=4")
    if args.output_dir is None or not args.output_dir.resolve().is_relative_to(ROOT):
        raise ValueError("Use a NEW result directory under this candidate directory")
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    sys.path[:0] = [str(ROOT), str(FP8_ROOT), str(ROOT.parent / "b12x_research"),
        str(ROOT.parent / "b12x_research/fusion_research"),
        str(ROOT.parent / "b12x_research/planner_research")]
    import probe_distributed_fp8 as base
    ev = base.Evidence(args.output_dir, rank)
    rt = None
    try:
        helper = base.import_helpers()
        rt = helper.import_runtime(args, rank, local_rank)
        t = rt.torch
        device = t.device("cuda", local_rank)
        with rt.set_current_vllm_config(rt.config), t.inference_mode():
            rt.init_distributed_environment(world_size=4, rank=rank,
                local_rank=local_rank, timeout=timedelta(seconds=args.timeout_seconds))
            rt.initialize_model_parallel(backend="nccl")
            rt.current_stream()
            from vllm.v1.worker.workspace import init_workspace_manager, use_workspace_lane, current_workspace_manager
            from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernelModularImpl
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation
            from b12x.moe import fused_moe
            import b12x_ep_adapter_v2 as ep_adapter
            import ownership_planner
            import fusion_entry
            import task3_b12x_global_model_integration as model_integration
            import entry
            import source_quant
            import fp8_async_bridge
            import graph_overlap
            init_workspace_manager(device, num_ubatches=2, num_lanes=2)
            overlay = helper.load_overlay()
            overlay.install()
            os.environ.update(TASK3_ENABLE_B12X_EP_RESEARCH="1",
                TASK3_B12X_EP_FUSED_MAP="1", TASK3_AGRS_FP8_RESEARCH="1",
                TASK3_AGRS_FP8_ASYNC_BRIDGE="1", TASK3_AGRS_GRAPH_OVERLAP="1")
            ep_adapter.install()
            ownership_planner.install_on_expert_class(
                ep_adapter.Task3B12xEPExpertsV2, global_experts=256, strategy="ownership")
            model_integration.install()
            entry.install()
            fp8_async_bridge.install(overlay)
            graph_metadata = graph_overlap.install(overlay)
            group = rt.get_ep_group()
            ops = Transport(rt)
            group.dispatch = ops.wrap_dispatch(group.dispatch)
            group.combine_into_output = ops.wrap_combine(group.combine_into_output)
            prepared = base.make_weights(t, fused_moe, device, rank)
            mapping = t.full((256,), -1, dtype=t.int32, device=device)
            mapping[t.arange(rank, 256, 4, device=device)] = t.arange(64, dtype=t.int32, device=device)
            activation = MoEActivation.SILU
            reducer = rt.TopKWeightAndReduceNoOP()
            empty = t.empty(0, dtype=t.uint8, device=device)
            experts, pfs = {}, {}
            native_graph = graph_overlap.GraphOverlap(
                overlay, overlay._prepare_async, overlay._finalize_async)
            for kind in ("bf16", "fp8"):
                ex = ep_adapter.make_numerical_test_experts(prepared, mapping, topk=6)
                ex.__class__ = (entry.experts_class() if kind == "fp8"
                    else model_integration.Task3B12xEPFusedGlobalModelExperts)
                experts[kind] = ex
                pf = rt.MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=4)
                if kind == "bf16":
                    # Actual candidate implementation with its BF16 quant branch.
                    pf.prepare_async = MethodType(
                        lambda instance, *a, **kw: native_graph.prepare(instance, *a, **kw), pf)
                    pf.finalize_async = MethodType(
                        lambda instance, *a, **kw: native_graph.finalize(instance, *a, **kw), pf)
                pfs[kind] = pf
            source_quant.warmup()
            ev.emit("initialized", candidate=graph_metadata,
                geometry={"E":256,"local_E":64,"H":4096,"I":2048,"topk":6},
                manager=type(group.device_communicator.all2all_manager).__name__,
                actual_expert_kernel=True, model_weights_read=False,
                CUDA_MODULE_LOADING=os.environ.get("CUDA_MODULE_LOADING"),
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
            records = []
            for case_index, counts in enumerate(args.matrix):
                total = sum(counts)
                inputs = [make_case_inputs(base,t,device,counts,rank,
                    34000 + case_index * 100 + ubatch * 17,args.route_mode) for ubatch in range(2)]
                buffers = {}
                for kind, ex in experts.items():
                    plan = ex._plan(tokens=total, topk=6, activation=activation,
                        apply_router_weight_on_input=False)
                    shapes = ex.workspace_shapes(total,4096,4096,6,256,64,None,activation)
                    buffers[kind] = []
                    for ubatch in range(2):
                        owner = object.__new__(FusedMoEKernelModularImpl)
                        owner.prepare_finalize, owner.fused_experts = pfs[kind], ex
                        buffers[kind].append(NS(owner=owner, plan=plan,
                            output=t.empty((counts[rank],4096),dtype=t.bfloat16,device=device)))
                selected = entry.dispatch_uses_fp8(mapping, total)
                assert selected == (buffers["fp8"][0].plan.launch_plan.implementation == "dynamic")

                last_layer_records = {}
                workspace_records = []

                def step(kind, ubatch, *, synchronous=False):
                    pf, ex, b = pfs[kind], experts[kind], buffers[kind][ubatch]
                    a, w, ids = inputs[ubatch]
                    if synchronous:
                        if kind == "bf16":
                            result = overlay._ORIGINAL_PREPARE(
                                pf,a,w,ids,256,mapping,False,ex.quant_config,True)
                        else:
                            result = pf.prepare(a,w,ids,256,mapping,False,ex.quant_config,True)
                    else:
                        result = b.owner._prepare(a,w,ids,256,mapping,False)
                    gathered, scales, meta, ids, weights = result
                    is_fp8 = kind == "fp8" and selected
                    assert gathered.dtype == (t.uint8 if is_fp8 else t.bfloat16)
                    assert (scales is not None) == is_fp8
                    snapshot = tuple(v.clone() if isinstance(v,t.Tensor) else v for v in result)
                    partial = b.owner._fused_experts(
                        t.bfloat16,gathered,scales,empty,empty,weights,ids,activation,
                        256,64,mapping,False,meta)
                    manager = current_workspace_manager()
                    slot = manager._get_workspace_id()
                    workspace_records.append(dict(
                        ubatch=rt.ubatching.dbo_current_ubatch_id(),
                        slot=slot,workspace_ptr=int(manager._current_workspaces[slot].data_ptr()),
                        partial_ptr=int(partial.data_ptr())))
                    partial_snapshot = partial.clone()
                    if synchronous:
                        overlay._ORIGINAL_FINALIZE(pf,b.output,partial,weights,ids,False,reducer)
                    else:
                        b.owner._finalize(b.output,partial,a,weights,ids,False,None,None)
                    return snapshot, b.output.clone(), int(partial.data_ptr()), partial_snapshot

                def sequential(kind, workspace_lane):
                    result, layer_records = [], [[], []]
                    for ubatch in range(2):
                        with use_workspace_lane(workspace_lane), helper.sizes_context(rt,counts):
                            for _ in range(args.layers + ubatch):
                                value = step(kind,ubatch,synchronous=True)
                                layer_records[ubatch].append(value)
                            result.append(value)
                    t.cuda.synchronize()
                    last_layer_records[kind] = layer_records
                    return result

                def start_dbo(kind, workspace_lane, compute, comm):
                    # All CUDA handles and threads exist before capture starts.
                    barrier = threading.Barrier(3, timeout=args.timeout_seconds)
                    contexts = []
                    for ubatch in range(2):
                        md = rt.DPMetadata(t.tensor(counts,dtype=t.int32),local_sizes=list(counts))
                        contexts.append(rt.ForwardContext(no_compile_layers={},
                            attn_metadata={},slot_mapping={},dp_metadata=md))
                    ubatches = rt.ubatching.make_ubatch_contexts(
                        2,compute,comm,contexts,barrier)
                    outputs, errors, layer_records = [None,None], [None,None], [[], []]
                    def worker(index):
                        try:
                            t.cuda.set_device(local_rank)
                            for stream in (compute,comm):
                                with t.cuda.stream(stream):
                                    t.cuda.current_blas_handle()
                            with t.inference_mode(), use_workspace_lane(workspace_lane), ubatches[index]:
                                for _ in range(args.layers + index):
                                    outputs[index] = step(kind,index)
                                    layer_records[index].append(outputs[index])
                        except BaseException:
                            errors[index] = traceback.format_exc()
                            for context in ubatches:
                                context.cpu_wait_event.set()
                    threads = [threading.Thread(target=worker,args=(i,),daemon=True) for i in range(2)]
                    for thread in threads:
                        thread.start()
                    barrier.wait()
                    def finish():
                        ubatches[0].cpu_wait_event.set()
                        deadline = time.monotonic() + args.timeout_seconds
                        for thread in threads:
                            thread.join(max(0.01,deadline-time.monotonic()))
                        if any(thread.is_alive() for thread in threads):
                            ev.emit("dbo_timeout",counts=counts,kind=kind,errors=errors)
                            os._exit(124)
                        if any(errors):
                            raise RuntimeError(json.dumps(errors))
                        last_layer_records[kind] = layer_records
                        return outputs
                    return finish

                def run_dbo(kind, workspace_lane, compute, comm, capture=False):
                    with rt.override_forward_context(None):
                        finish = start_dbo(kind,workspace_lane,compute,comm)
                        if capture:
                            graph = t.cuda.CUDAGraph()
                            with t.cuda.graph(graph,stream=compute,capture_error_mode="global"):
                                outputs = finish()
                            return graph, outputs
                        result = finish()
                    t.cuda.set_stream(compute)
                    t.cuda.synchronize()
                    return None, result

                def check_results(actual, expected):
                    checks = []
                    for (snap,out,_,partial),(ref,refout,_,refpartial) in zip(actual,expected):
                        for i,(a,b) in enumerate(zip(snap,ref)):
                            if a is None or b is None:
                                assert a is b, i
                            else:
                                assert a.dtype == b.dtype and a.shape == b.shape, i
                                t.testing.assert_close(a.float(),b.float(),rtol=0,atol=0,
                                    msg=f"dispatch order/payload/scale slot {i}")
                        item = base.metrics(t,refout,out)
                        base.assert_metrics(item)
                        ev.emit("numerical_detail",output=item,
                            partial_before_RS=base.metrics(t,refpartial,partial))
                        if args.route_mode == "one_active":
                            t.testing.assert_close(partial,refpartial,rtol=0,atol=0,
                                msg="one_active partial must be deterministic")
                            t.testing.assert_close(out,refout,rtol=0,atol=0,
                                msg="one_active RS output must be deterministic")
                            active_owner=snap[3][:,0].remainder(4)
                            nonowned=active_owner!=rank
                            if bool(t.count_nonzero(partial[nonowned])):
                                raise AssertionError("Nonowner emitted a nonzero one_active partial")
                        else:
                            # Exact transport is required above. Atomic scatter's
                            # elementwise allclose is diagnostic, not a gate that
                            # the unchanged synchronous path itself cannot meet.
                            item["diagnostic_allclose"]=bool(t.allclose(out,refout,rtol=1e-2,atol=2e-3))
                        checks.append(item)
                    return checks

                def check_rank_order(actual, kind, seeds):
                    rows = []
                    for ubatch,(snapshot,_,_,_) in enumerate(actual):
                        all_inputs = [make_case_inputs(base,t,device,counts,r,seeds[ubatch],args.route_mode)
                            for r in range(4)]
                        expected_ids = t.cat([v[2] for v in all_inputs])
                        expected_weights = t.cat([v[1] for v in all_inputs])
                        t.testing.assert_close(snapshot[3],expected_ids,rtol=0,atol=0)
                        t.testing.assert_close(snapshot[4],expected_weights,rtol=0,atol=0)
                        if kind == "fp8" and selected:
                            quantized = [source_quant.quantize(v[0]) for v in all_inputs]
                            expected_a = t.cat([v[0] for v in quantized])
                            expected_scale = t.cat([v[1] for v in quantized])
                            t.testing.assert_close(snapshot[1],expected_scale,rtol=0,atol=0)
                        else:
                            expected_a = t.cat([v[0] for v in all_inputs])
                        t.testing.assert_close(snapshot[0],expected_a,rtol=0,atol=0)
                        rows.append({"ubatch":ubatch,"rank_order":"0,1,2,3","seed":seeds[ubatch]})
                    return rows

                for workspace_lane in args.lanes:
                    graphs, captured, references, proofs, captured_layers = {}, {}, {}, {}, {}
                    compute,comm = t.cuda.Stream(),t.cuda.Stream()
                    compute.wait_stream(rt.current_stream())
                    t.cuda.set_stream(compute)
                    for kind in ("bf16","fp8"):
                        # Compile/load all actual expert paths before any DBO/capture.
                        for _ in range(args.warmup):
                            sequential(kind,workspace_lane)
                        for _ in range(args.warmup):
                            _,warm = run_dbo(kind,workspace_lane,compute,comm)
                        reference = sequential(kind,workspace_lane)
                        helper.coordinated_check(rt,ev,"eager-dbo-reference",
                            lambda: check_results(warm,reference))
                        ops.start(f"capture/{case_index}/{workspace_lane}/{kind}")
                        workspace_records.clear()
                        graphs[kind],captured[kind] = run_dbo(
                            kind,workspace_lane,compute,comm,capture=True)
                        captured_layers[kind] = last_layer_records[kind]
                        items = list(ops.items)
                        workspace_proof = list(workspace_records)
                        def validate_transport():
                            expected_count = args.layers * 2 + 1
                            ag = [v for v in items if v["operation"]=="AG"]
                            rs = [v for v in items if v["operation"]=="RS"]
                            assert len(ag)==len(rs)==expected_count,items
                            for item in items:
                                assert item["capturing"] and item["stream"]==int(comm.cuda_stream),item
                            for ubatch in range(2):
                                assert sum(v["ubatch"]==ubatch for v in ag)==args.layers+ubatch
                            for item in ag:
                                assert item["dtypes"][0]==("torch.uint8" if kind=="fp8" and selected else "torch.bfloat16")
                            for item in rs:
                                assert item["input_dtype"]==item["output_dtype"]=="torch.bfloat16"
                            assert len({row[2] for row in captured[kind]})==2
                            lane_ptrs={}
                            for w in workspace_proof:
                                assert w["slot"]==w["ubatch"]*2+workspace_lane,w
                                lane_ptrs.setdefault(w["ubatch"],set()).add(w["workspace_ptr"])
                            assert set(lane_ptrs)=={0,1}
                            assert all(len(v)==1 for v in lane_ptrs.values())
                            assert not lane_ptrs[0]&lane_ptrs[1],lane_ptrs
                            return items
                        proofs[kind] = helper.coordinated_check(rt,ev,"capture-transport",validate_transport)
                        signature = [(v["operation"],v["ubatch"]) for v in items]
                        signatures = [None] * 4
                        rt.dist.all_gather_object(signatures,signature,group=rt.get_dp_group().cpu_group)
                        assert all(item==signature for item in signatures),"Rank collective order diverged"
                        ev.emit("capture_transport_pass",counts=counts,kind=kind,
                            workspace_lane=workspace_lane,collective_order=signature,
                            compute_stream=int(compute.cuda_stream),comm_stream=int(comm.cuda_stream),
                            operations=proofs[kind],workspace=workspace_proof)
                    if args.diagnose_only:
                        def clone_tree(value, cpu=False):
                            if isinstance(value,t.Tensor):
                                return value.detach().cpu().clone() if cpu else value.clone()
                            if isinstance(value,tuple):
                                return tuple(clone_tree(v,cpu) for v in value)
                            if isinstance(value,list):
                                return [clone_tree(v,cpu) for v in value]
                            if isinstance(value,dict):
                                return {k:clone_tree(v,cpu) for k,v in value.items()}
                            return value

                        def detailed_error(left,right):
                            metric=base.metrics(t,left,right)
                            if not left.numel():
                                return dict(metric,max_abs=0.0,strict_mismatches=0)
                            af,bf=left.float(),right.float()
                            error=(af-bf).abs()
                            close=t.isclose(left,right,rtol=1e-2,atol=2e-3)
                            k=min(8,error.numel())
                            maxima,indices=error.flatten().topk(k)
                            metric.update(max_abs=float(error.max()),
                                strict_mismatches=int((~close).sum()),
                                max_reference_abs=float(af.abs().max()),
                                worst=[dict(index=int(i),reference=float(af.flatten()[i]),
                                    candidate=float(bf.flatten()[i]),absolute=float(v))
                                    for i,v in zip(indices.tolist(),maxima.tolist())])
                            return metric

                        def layer_comparison(left,right):
                            comparison=[]
                            for ubatch,(ll,rr) in enumerate(zip(left,right)):
                                assert len(ll)==len(rr)==args.layers+ubatch
                                for layer,(a,b) in enumerate(zip(ll,rr)):
                                    # Routing, payload and scales must remain exact even in diagnosis.
                                    for av,bv in zip(a[0],b[0]):
                                        if av is None or bv is None:
                                            assert av is bv
                                        else:
                                            t.testing.assert_close(av.float(),bv.float(),rtol=0,atol=0)
                                    comparison.append(dict(ubatch=ubatch,layer=layer,
                                        partial_before_RS=detailed_error(a[3],b[3]),
                                        final_output=detailed_error(a[1],b[1])))
                            return comparison

                        diagnostic={}
                        for kind in ("bf16","fp8"):
                            sync_runs,graph_runs=[],[]
                            for repeat in range(args.diagnose_rounds):
                                sequential(kind,workspace_lane)
                                sync_runs.append(clone_tree(last_layer_records[kind]))
                                graphs[kind].replay()
                                t.cuda.synchronize()
                                graph_runs.append(clone_tree(captured_layers[kind]))
                                ev.emit("diagnostic_round",kind=kind,repeat=repeat,
                                    counts=counts,workspace_lane=workspace_lane)
                            def make_detail():
                                return dict(
                                    sync_self=[layer_comparison(sync_runs[0],v) for v in sync_runs[1:]],
                                    graph_self=[layer_comparison(graph_runs[0],v) for v in graph_runs[1:]],
                                    sync_vs_graph=[layer_comparison(a,b) for a,b in zip(sync_runs,graph_runs)])
                            diagnostic[kind]=helper.coordinated_check(rt,ev,"diagnostic-prepared-exact",make_detail)
                            raw=args.output_dir/f"rank{rank}.case{case_index}.lane{workspace_lane}.{kind}.diagnostic.pt"
                            t.save(clone_tree(dict(sync=sync_runs[0],graph=graph_runs[0]),cpu=True),raw)
                            del sync_runs,graph_runs
                        diag=dict(counts=counts,workspace_lane=workspace_lane,fp8_selected=selected,
                            capture_transport=proofs,repeats=args.diagnose_rounds,
                            numerical=diagnostic,qualification_pass=False,
                            criterion="diagnosis only; original strict threshold unchanged")
                        ev.emit("diagnostic_complete",**diag)
                        records.append(diag)
                        del graphs,captured,references,captured_layers
                        t.cuda.synchronize()
                        continue
                    replay_checks = []
                    for replay in range(args.graph_replays):
                        seeds = [44000+case_index*1000+workspace_lane*200+i*17+replay*37 for i in range(2)]
                        for ubatch in range(2):
                            fresh = make_case_inputs(base,t,device,counts,rank,seeds[ubatch],args.route_mode)
                            for target,new in zip(inputs[ubatch],fresh):
                                target.copy_(new)
                        for kind in ("bf16","fp8"):
                            # Reference runs change eager storage/events before each replay.
                            references[kind] = sequential(kind,workspace_lane)
                            graphs[kind].replay()
                            t.cuda.synchronize()
                            proof = helper.coordinated_check(rt,ev,"graph-replay-reference",
                                lambda: check_results(captured[kind],references[kind]))
                            rank_order = helper.coordinated_check(rt,ev,"graph-rank-order",
                                lambda: check_rank_order(captured[kind],kind,seeds))
                            replay_checks.append(dict(replay=replay,kind=kind,numerical=proof,rank_order=rank_order))
                        # FP8 accuracy is separately checked against BF16 using existing tolerance.
                        cross = [base.metrics(t,a[1],b[1]) for a,b in zip(references["bf16"],references["fp8"])]
                        helper.coordinated_check(rt,ev,"fp8-bf16",lambda:[base.assert_metrics(v) for v in cross])
                    if args.trace and case_index==0 and workspace_lane==args.lanes[0]:
                        rt.dist.barrier(group=rt.get_dp_group().cpu_group)
                        with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU,t.profiler.ProfilerActivity.CUDA]) as prof:
                            rt.dist.barrier(group=rt.get_dp_group().cpu_group)
                            with t.profiler.record_function("task3_graph_overlap_qualification"):
                                for _ in range(5):
                                    graphs["fp8"].replay()
                                t.cuda.synchronize()
                        prof.export_chrome_trace(str(args.output_dir/f"rank{rank}.graph-overlap.trace.json"))
                    row=dict(counts=counts,route_mode=args.route_mode,workspace_lane=workspace_lane,fp8_selected=selected,
                        layers=[args.layers,args.layers+1],capture_transport=proofs,
                        changed_replays=replay_checks,full_model_score=None)
                    records.append(row)
                    ev.emit("case_pass",**row)
                    del graphs,captured,references
                    t.cuda.synchronize()
            rt.dist.barrier(group=rt.get_dp_group().cpu_group)
            ev.emit("complete",status="diagnostic_only" if args.diagnose_only or args.route_mode=="random" else "pass",cases=len(records),
                qualification="actual four-rank AgRs/B12X DBO CUDA graph numerical gate",
                model_accuracy=False,full_workload_throughput=False)
    except BaseException:
        ev.emit("failure",traceback=traceback.format_exc())
        raise
    finally:
        if rt is not None:
            rt.destroy_model_parallel()
            rt.destroy_distributed_environment()
        ev.handle.close()


if __name__ == "__main__":
    main()
