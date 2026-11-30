"""Real 4-GPU AgRs prepare/finalize correctness and CUDA graph canaries.

No GPU is touched for --help or --cpu-check. Runtime requires torchrun with
exactly CUDA_VISIBLE_DEVICES=4,5,6,7. It never reads model weights or starts a
server, and installs the overlay only in its four temporary worker processes.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import threading
import time
import traceback
from types import SimpleNamespace

DEFAULT_SIZES = "32,32,32,32;1,1,1,1;0,1,3,7;7,0,1,3;1,3,7,0"
PROFILE_NAMES = ("unquantized", "deferred", "fp8-static", "fp8-token")
REDUCER_NAMES = ("noop", "contiguous", "delegate")


def parse_sizes(text):
    result = []
    for group in text.split(";"):
        sizes = tuple(int(item) for item in group.split(","))
        if len(sizes) != 4 or min(sizes) < 0 or sum(sizes) == 0:
            raise ValueError("each sizes group needs four nonnegative counts and a positive sum")
        result.append(sizes)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu-check", action="store_true")
    p.add_argument("--mode", choices=("eager", "graph", "both"), default="eager")
    p.add_argument("--sizes", default=DEFAULT_SIZES)
    p.add_argument("--profiles", default="unquantized,deferred")
    p.add_argument("--reducers", default="noop,contiguous,delegate")
    p.add_argument("--hidden-size", type=int, default=256)
    p.add_argument("--top-k", type=int, choices=(1, 2), default=2)
    p.add_argument("--router-weight-on-input", action="store_true")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--graph-replays", type=int, default=5)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--independent-gemm-size", type=int, default=512)
    p.add_argument("--independent-gemm-m", type=int)
    p.add_argument("--independent-gemm-k", type=int)
    p.add_argument("--independent-gemm-n", type=int)
    p.add_argument("--independent-gemms", type=int, default=2)
    p.add_argument("--dbo", action="store_true", help="also run native two-thread UBatchContext canaries")
    p.add_argument("--dbo-layers", type=int, default=3)
    p.add_argument("--trace", action="store_true", help="export one eager rank-local CUDA trace per rank")
    p.add_argument("--trace-schedule", choices=("background", "graph", "dbo"), default="background")
    p.add_argument("--trace-steps", type=int, default=8)
    p.add_argument("--timeout-seconds", type=int, default=120)
    p.add_argument("--output-dir", type=Path)
    return p


def validate_args(args):
    args.size_matrix = parse_sizes(args.sizes)
    args.profile_list = args.profiles.split(",")
    args.reducer_list = args.reducers.split(",")
    if not set(args.profile_list) <= set(PROFILE_NAMES):
        raise ValueError(f"profiles must be selected from {PROFILE_NAMES}")
    if not set(args.reducer_list) <= set(REDUCER_NAMES):
        raise ValueError(f"reducers must be selected from {REDUCER_NAMES}")
    if args.hidden_size < 128 or args.hidden_size % 128:
        raise ValueError("hidden-size must be a positive multiple of 128")
    if args.router_weight_on_input and args.top_k != 1:
        raise ValueError("--router-weight-on-input requires --top-k 1")
    if min(args.rounds, args.graph_replays, args.warmup, args.dbo_layers) < 1:
        raise ValueError("rounds, graph-replays, warmup and dbo-layers must be positive")
    if args.independent_gemms < 0 or args.independent_gemm_size < 1:
        raise ValueError("independent GEMM count must be nonnegative and size positive")
    if any(value is not None and value < 1 for value in (args.independent_gemm_m, args.independent_gemm_k, args.independent_gemm_n)):
        raise ValueError("explicit independent GEMM dimensions must be positive")
    if args.trace_steps < 1:
        raise ValueError("trace-steps must be positive")
    if args.trace and args.trace_schedule == "graph" and args.mode == "eager":
        raise ValueError("--trace-schedule graph requires --mode graph or both")


def cpu_check(args):
    import ast
    validate_args(args)
    for path in (Path(__file__), Path(__file__).with_name("agrs_async_nightly.py")):
        ast.parse(path.read_text(), filename=str(path))
    assert parse_sizes("0,1,3,7") == [(0, 1, 3, 7)]
    for bad in ("0,0,0,0", "1,2,3", "-1,2,3,4"):
        try:
            parse_sizes(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid matrix accepted: {bad}")
    assert not any(name == "torch" or name.startswith("vllm") for name in sys.modules)
    print(json.dumps({
        "status": "cpu_check_passed", "gpu_initialized": False,
        "sizes": args.size_matrix, "profiles": args.profile_list,
        "reducers": args.reducer_list,
        "eager_cases": len(args.size_matrix) * len(args.profile_list) * len(args.reducer_list),
        "rounds_per_case": args.rounds,
    }, indent=2))


class Evidence:
    def __init__(self, directory, rank):
        self.directory, self.rank = directory, rank
        directory.mkdir(parents=True, exist_ok=True)
        self.file = (directory / f"rank{rank}.jsonl").open("x", buffering=1)

    def emit(self, event, **fields):
        record = {"utc": datetime.now(timezone.utc).isoformat(), "rank": self.rank, "event": event, **fields}
        self.file.write(json.dumps(record, default=str) + "\n")
        if self.rank == 0:
            print(json.dumps(record, default=str), flush=True)


def load_overlay():
    path = Path(__file__).with_name("agrs_async_nightly.py")
    spec = importlib.util.spec_from_file_location("task3_agrs_microbench_overlay", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def import_runtime(args, rank, local_rank):
    import torch
    import torch.distributed as dist
    import vllm
    from vllm.config import ParallelConfig, SchedulerConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment, destroy_model_parallel,
        get_dp_group, get_ep_group, init_distributed_environment, initialize_model_parallel,
    )
    from vllm.forward_context import (
        DPMetadata, ForwardContext, override_forward_context,
    )
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPModular,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceContiguous, TopKWeightAndReduceDelegate, TopKWeightAndReduceNoOP,
    )
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import current_stream
    from vllm.v1.worker import ubatching
    torch.cuda.set_device(local_rank)
    # Match task3's qualified service envelope.  The synthetic gate must not
    # silently default to vLLM's 2048-token scheduler capacity: the real mixed
    # path reaches global DP rows up to 4*8192 and the AgRs persistent combine
    # domain is deliberately capacity-checked.
    config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_model_len=132099, is_encoder_decoder=False,
            max_num_batched_tokens=8192, max_num_seqs=32,
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=1, pipeline_parallel_size=1,
            data_parallel_size=4, data_parallel_rank=rank,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
            distributed_executor_backend="external_launcher",
            disable_custom_all_reduce=True,
        ),
    )
    return SimpleNamespace(**locals())


@contextmanager
def sizes_context(rt, sizes):
    cpu = rt.torch.tensor(sizes, dtype=rt.torch.int32, device="cpu")
    metadata = rt.DPMetadata(cpu)
    context = rt.ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}, dp_metadata=metadata)
    with metadata.sp_local_sizes(sequence_parallel_size=1), rt.override_forward_context(context):
        yield context


def make_inputs(rt, args, sizes, seed, rank=None):
    t = rt.torch
    rank = rt.rank if rank is None else rank
    n = sizes[rank]
    idx = t.arange(n * args.hidden_size, dtype=t.int64, device="cuda").reshape(n, args.hidden_size)
    # Binary fractions keep every partial BF16 RS sum exact for this 4-rank,
    # top-k<=2 matrix. Vary rows as well as columns so token reordering matters.
    a = (((idx + idx // args.hidden_size + rank * 3 + seed * 5).remainder(4) - 2).float() / 2).to(t.bfloat16)
    rows = t.arange(n * args.top_k, dtype=t.int64, device="cuda").reshape(n, args.top_k)
    ids = (rows + rank * 7 + seed).remainder(32).to(t.int32)
    weights = t.empty((n, args.top_k), dtype=t.float32, device="cuda")
    if args.top_k == 1:
        weights.fill_(0.5)
    else:
        weights[:, 0].fill_(0.25)
        weights[:, 1].fill_(0.75)
    return a, weights, ids


def quant_config(rt, profile):
    if profile in ("unquantized", "deferred"):
        return rt.FusedMoEQuantConfig.make()
    if profile == "fp8-static":
        return rt.FusedMoEQuantConfig.make(
            quant_dtype=rt.current_platform.fp8_dtype(),
            a1_scale=rt.torch.tensor(1.0, dtype=rt.torch.float32, device="cuda"),
        )
    return rt.FusedMoEQuantConfig.make(
        quant_dtype=rt.current_platform.fp8_dtype(), per_act_token_quant=True,
    )


def clone_prepared(value):
    return tuple(item.clone() if hasattr(item, "clone") else item for item in value)


def synthetic_experts(rt, args, prepared, reducer_name):
    base = prepared[0].to(rt.torch.bfloat16)
    if reducer_name == "noop":
        return base * (rt.rank + 1)
    return rt.torch.stack([base * ((rt.rank + 1) * (k + 1)) for k in range(args.top_k)], dim=1)


def independent_compute(rt, args, gemm):
    for _ in range(args.independent_gemms):
        rt.torch.mm(gemm[0], gemm[1], out=gemm[2])


def pipeline(rt, args, pf, inputs, quant, profile, reducer_name, gemm, *, asynchronous, dbo=False):
    # Invoke the installed ModularKernel's real callback/yield implementation,
    # not a hand-written imitation. Only expert math is synthetic here.
    from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernelModularImpl
    a, weights, ids = inputs
    reducer = {
        "noop": rt.TopKWeightAndReduceNoOP,
        "contiguous": rt.TopKWeightAndReduceContiguous,
        "delegate": rt.TopKWeightAndReduceDelegate,
    }[reducer_name]()
    if asynchronous:
        owner = object.__new__(FusedMoEKernelModularImpl)
        owner.prepare_finalize = pf
        owner.fused_experts = SimpleNamespace(
            quant_config=quant, expects_unquantized_inputs=profile == "deferred",
            finalize_weight_and_reduce_impl=lambda: reducer)
        prepared = owner._prepare(a, weights, ids, 32, None, args.router_weight_on_input)
    else:
        prepared = pf.prepare(a, weights, ids, 32, None, args.router_weight_on_input,
                              quant, defer_input_quant=profile == "deferred")
    independent_compute(rt, args, gemm)
    fused = synthetic_experts(rt, args, prepared, reducer_name)
    alias = pf.allocate_fused_expert_output(tuple(fused.shape), fused.dtype, fused.device, reducer)
    if alias is not None:
        alias.copy_(fused)
        fused = alias
    output = rt.torch.empty((a.shape[0], args.hidden_size), dtype=rt.torch.bfloat16, device=a.device)
    if asynchronous:
        owner._finalize(output, fused, a, prepared[4], prepared[3],
                        args.router_weight_on_input,
                        lambda hidden, order: independent_compute(rt, args, gemm), a)
    else:
        pf.finalize(output, fused, prepared[4], prepared[3],
                    args.router_weight_on_input, reducer)
        independent_compute(rt, args, gemm)
    return clone_prepared(prepared), output


def compare(rt, actual, expected):
    max_abs = 0.0
    for label, left, right in (
        *((f"prepare[{i}]", a, b) for i, (a, b) in enumerate(zip(actual[0], expected[0]))),
        ("finalize", actual[1], expected[1]),
    ):
        if left is None or right is None:
            if left is not right:
                raise AssertionError(f"{label}: metadata/scale presence changed")
            continue
        if left.dtype != right.dtype or left.shape != right.shape:
            raise AssertionError(f"{label}: dtype/shape changed: {left.dtype, left.shape} vs {right.dtype, right.shape}")
        # Cast float8 to FP32 because many comparison ops do not accept float8.
        rt.torch.testing.assert_close(left.float(), right.float(), rtol=0, atol=0, msg=label)
        if left.numel():
            max_abs = max(max_abs, (left.float() - right.float()).abs().max().item())
    return max_abs


def analytic_check(rt, args, sizes, seed, prepared, output, profile, reducer):
    # Independent input/rank-order oracle, separate from both AgRs executions.
    all_inputs = [make_inputs(rt, args, sizes, seed, rank) for rank in range(4)]
    expected_ids = rt.torch.cat([item[2] for item in all_inputs], dim=0)
    expected_weights = rt.torch.cat([item[1] for item in all_inputs], dim=0)
    rt.torch.testing.assert_close(prepared[3], expected_ids, rtol=0, atol=0)
    rt.torch.testing.assert_close(prepared[4], expected_weights, rtol=0, atol=0)
    if profile not in ("unquantized", "deferred"):
        return  # FP8 tensor/scales are checked bit-exactly against sync prepare.
    base = rt.torch.cat([item[0] for item in all_inputs], dim=0)
    if args.router_weight_on_input:
        base = base * expected_weights.to(base.dtype)
    rt.torch.testing.assert_close(prepared[0], base, rtol=0, atol=0)
    if prepared[1] is not None or prepared[2] is not None:
        raise AssertionError("unquantized/deferred path unexpectedly produced scale/meta")
    factors = 1.0 if reducer == "noop" else sum(
        (k + 1) * (1.0 if args.router_weight_on_input else (0.5 if args.top_k == 1 else (0.25, 0.75)[k]))
        for k in range(args.top_k)
    )
    offset = sum(sizes[:rt.rank])
    expected = (base[offset:offset + sizes[rt.rank]].float() * (10 * factors)).to(output.dtype)
    rt.torch.testing.assert_close(output, expected, rtol=0, atol=0)


def coordinated_check(rt, evidence, stage, check):
    failure = None
    result = None
    try:
        result = check()
    except Exception:
        failure = traceback.format_exc()
    failures = [None] * 4
    rt.dist.all_gather_object(failures, failure, group=rt.get_dp_group().cpu_group)
    if any(failures):
        evidence.emit("numerical_failure", stage=stage, rank_failures=failures)
        raise AssertionError(f"coordinated check failed at {stage}; see rank logs")
    return result


def elapsed_summary(samples):
    return {"mean_ms": statistics.mean(samples), "p50_ms": statistics.median(samples), "min_ms": min(samples), "max_ms": max(samples)}


def eager_case(rt, args, evidence, pf, sizes, profile, reducer, gemm):
    quant = quant_config(rt, profile)
    measurements = {"sync": [], "async": []}
    for iteration in range(args.warmup + args.rounds):
        seed = 17 + iteration
        inputs = make_inputs(rt, args, sizes, seed)
        results = {}
        # Alternate order to reduce systematic first/second execution bias.
        order = (False, True) if iteration % 2 == 0 else (True, False)
        for asynchronous in order:
            rt.torch.cuda.synchronize()
            start = time.perf_counter()
            with sizes_context(rt, sizes):
                result = pipeline(rt, args, pf, inputs, quant, profile, reducer, gemm, asynchronous=asynchronous)
            rt.torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            results[asynchronous] = result
            if iteration >= args.warmup:
                measurements["async" if asynchronous else "sync"].append(elapsed)
        coordinated_check(rt, evidence, f"eager/{sizes}/{profile}/{reducer}/{iteration}", lambda: (
            compare(rt, results[True], results[False]),
            analytic_check(rt, args, sizes, seed, *results[True], profile, reducer),
        ))
    evidence.emit("eager_pass", sizes=sizes, profile=profile, reducer=reducer,
                  rounds=args.rounds, measurements={name: elapsed_summary(values) for name, values in measurements.items()},
                  timing_scope="diagnostic Python+allocation+CUDA wall; not model throughput")


def graph_case(rt, args, evidence, pf, sizes, profile, reducer, gemm):
    quant = quant_config(rt, profile)
    static_inputs = make_inputs(rt, args, sizes, 0)
    for _ in range(args.warmup):
        with sizes_context(rt, sizes):
            pipeline(rt, args, pf, static_inputs, quant, profile, reducer, gemm, asynchronous=True)
    rt.torch.cuda.synchronize()
    graph = rt.torch.cuda.CUDAGraph()
    with sizes_context(rt, sizes), rt.torch.cuda.graph(graph, stream=rt.current_stream()):
        captured = pipeline(rt, args, pf, static_inputs, quant, profile, reducer, gemm, asynchronous=True)
    times = []
    for replay in range(args.graph_replays):
        seed = replay + 83
        fresh = make_inputs(rt, args, sizes, seed)
        for target, source in zip(static_inputs, fresh):
            target.copy_(source)
        with sizes_context(rt, sizes):
            reference = pipeline(rt, args, pf, static_inputs, quant, profile, reducer, gemm, asynchronous=False)
        rt.torch.cuda.synchronize()
        start = time.perf_counter()
        graph.replay()
        rt.torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
        coordinated_check(rt, evidence, f"graph/{sizes}/{profile}/{reducer}/{replay}", lambda: (
            compare(rt, captured, reference),
            analytic_check(rt, args, sizes, seed, *captured, profile, reducer),
        ))
        # Exercise graph -> eager async -> graph reuse of the same persistent
        # combine staging with changed token contents and routes. This is not
        # included in graph timing. The explicit device join is the capture/
        # replay ownership boundary, not a replacement for async dependencies.
        eager_seed = replay + 151
        eager_inputs = make_inputs(rt, args, sizes, eager_seed)
        with sizes_context(rt, sizes):
            eager_result = pipeline(rt, args, pf, eager_inputs, quant, profile, reducer, gemm, asynchronous=True)
            eager_reference = pipeline(rt, args, pf, eager_inputs, quant, profile, reducer, gemm, asynchronous=False)
        rt.torch.cuda.synchronize()
        coordinated_check(rt, evidence, f"graph-eager/{sizes}/{profile}/{reducer}/{replay}", lambda: (
            compare(rt, eager_result, eager_reference),
            analytic_check(rt, args, sizes, eager_seed, *eager_result, profile, reducer),
        ))
    evidence.emit("graph_pass", sizes=sizes, profile=profile, reducer=reducer,
                  replays=args.graph_replays, interleaved_eager_checks=args.graph_replays,
                  replay_wall=elapsed_summary(times))


def dbo_case(rt, args, evidence, pf, sizes, profile, reducer, gemm, references=None):
    # Exercise actual vLLM threading events/hooks, using two distinct inputs and
    # multiple layers so that hooks are also flushed on the next layer's entry.
    quant = quant_config(rt, profile)
    seeds = (217, 223)
    inputs = [make_inputs(rt, args, sizes, seed) for seed in seeds]
    if references is None:
        references = []
        for item in inputs:
            with sizes_context(rt, sizes):
                references.append(pipeline(rt, args, pf, item, quant, profile, reducer, gemm, asynchronous=False))
    rt.torch.cuda.synchronize()
    compute, comm = rt.current_stream(), rt.torch.cuda.Stream()
    barrier = threading.Barrier(3, timeout=args.timeout_seconds)
    contexts = []
    for _ in range(2):
        metadata = rt.DPMetadata(rt.torch.tensor(sizes, dtype=rt.torch.int32), local_sizes=list(sizes))
        contexts.append(rt.ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}, dp_metadata=metadata))
    ubatches = rt.ubatching.make_ubatch_contexts(2, compute, comm, contexts, barrier)
    results, errors = [None, None], [None, None]
    combine_ptrs = [None, None]

    def worker(index):
        try:
            rt.torch.cuda.set_device(rt.local_rank)
            with rt.torch.inference_mode(), ubatches[index]:
                staging = pf._allocate_combine_input((sum(sizes),args.hidden_size),rt.torch.bfloat16,rt.torch.device("cuda",rt.local_rank))
                combine_ptrs[index] = staging.data_ptr()
                for _ in range(args.dbo_layers + index):
                    results[index] = pipeline(rt, args, pf, inputs[index], quant, profile, reducer, gemm, asynchronous=True, dbo=True)
        except BaseException:
            errors[index] = traceback.format_exc()
            # Wake any peer left sleeping after an exception; its own context
            # checks remain active and the complete run still fails closed.
            for context in ubatches:
                context.cpu_wait_event.set()

    with rt.override_forward_context(None):
        threads = [threading.Thread(target=worker, args=(index,), daemon=True) for index in range(2)]
        for thread in threads:
            thread.start()
        barrier.wait()
        ubatches[0].cpu_wait_event.set()
        for thread in threads:
            thread.join(timeout=args.timeout_seconds)
        if any(thread.is_alive() for thread in threads):
            evidence.emit("dbo_timeout", sizes=sizes, profile=profile, reducer=reducer, errors=errors)
            # Do not attempt communicator destruction while stuck CUDA threads
            # may still issue collectives. torchrun kills the remaining workers.
            os._exit(124)
    rt.torch.cuda.set_stream(compute)
    rt.torch.cuda.synchronize()

    def check():
        if any(errors):
            raise AssertionError(json.dumps(errors))
        if not all(combine_ptrs) or combine_ptrs[0] == combine_ptrs[1]:
            raise AssertionError(f"DBO staging alias: {combine_ptrs}")
        for index in range(2):
            compare(rt, results[index], references[index])
            analytic_check(rt, args, sizes, seeds[index], *results[index], profile, reducer)

    coordinated_check(rt, evidence, f"dbo/{sizes}/{profile}/{reducer}", check)
    evidence.emit("dbo_pass", sizes=sizes, profile=profile, reducer=reducer,
                  microbatches=2, layers_by_lane=[args.dbo_layers,args.dbo_layers+1], native_ubatch_context=True, actual_modular_kernel_callbacks=True, absent_peer_tail=True, combine_storage_pointers=combine_ptrs)


def collect_trace(rt, args, evidence, pf, gemm):
    sizes = args.size_matrix[0]
    profile, reducer = args.profile_list[0], args.reducer_list[0]
    inputs, quant = make_inputs(rt, args, sizes, 997), quant_config(rt, profile)
    graph, references = None, None
    # Prepare every lazy allocation and the reference outside the trace window.
    if args.trace_schedule == "graph":
        for _ in range(args.warmup):
            with sizes_context(rt, sizes):
                pipeline(rt, args, pf, inputs, quant, profile, reducer, gemm, asynchronous=True)
        rt.torch.cuda.synchronize()
        graph = rt.torch.cuda.CUDAGraph()
        with sizes_context(rt, sizes), rt.torch.cuda.graph(graph, stream=rt.current_stream()):
            result = pipeline(rt, args, pf, inputs, quant, profile, reducer, gemm, asynchronous=True)
        for _ in range(args.warmup):
            graph.replay()
    elif args.trace_schedule == "dbo":
        references = []
        for seed in (217, 223):
            with sizes_context(rt, sizes):
                references.append(pipeline(rt, args, pf, make_inputs(rt, args, sizes, seed), quant,
                                           profile, reducer, gemm, asynchronous=False))
        dbo_case(rt, args, evidence, pf, sizes, profile, reducer, gemm, references=references)
    rt.torch.cuda.synchronize()
    activities = [rt.torch.profiler.ProfilerActivity.CPU, rt.torch.profiler.ProfilerActivity.CUDA]
    with rt.torch.profiler.profile(activities=activities) as trace:
        # Profilers start independently in four OS processes. A barrier *after*
        # __enter__ prevents early ranks from spending tens of ms in NCCL while
        # another rank is still starting its profiler. Sync then drains all GPU
        # work before the explicit measured range starts.
        rt.dist.barrier(group=rt.get_dp_group().cpu_group)
        rt.torch.cuda.synchronize()
        with rt.torch.profiler.record_function("task3_aligned_trace_window"):
            for _ in range(args.trace_steps):
                if graph is not None:
                    graph.replay()
                elif args.trace_schedule == "dbo":
                    dbo_case(rt, args, evidence, pf, sizes, profile, reducer, gemm, references=references)
                else:
                    with sizes_context(rt, sizes):
                        pipeline(rt, args, pf, inputs, quant, profile, reducer, gemm, asynchronous=True)
            rt.torch.cuda.synchronize()
        rt.dist.barrier(group=rt.get_dp_group().cpu_group)
    path = args.output_dir / f"rank{rt.rank}.trace.json"
    trace.export_chrome_trace(str(path))
    evidence.emit("trace_saved", path=str(path), trace_schedule=args.trace_schedule,
                  steps=args.trace_steps, aligned_after_profiler_start=True,
                  independent_gemm_shapes=[list(item.shape) for item in gemm])


def main():
    args = parser().parse_args()
    if args.cpu_check:
        cpu_check(args)
        return
    validate_args(args)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "4,5,6,7":
        raise RuntimeError("set CUDA_VISIBLE_DEVICES exactly to 4,5,6,7 before torchrun")
    if int(os.environ.get("WORLD_SIZE", "0")) != 4 or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != 4:
        raise RuntimeError("this benchmark requires single-node torchrun --nproc-per-node=4")
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    if args.output_dir is None:
        raise ValueError("--output-dir is required; use a new task3-owned evidence directory")
    root = Path("/home/zoujiarui/aiinfra/task3").resolve()
    if not args.output_dir.resolve().is_relative_to(root):
        raise ValueError("--output-dir must be inside /home/zoujiarui/aiinfra/task3")
    evidence = Evidence(args.output_dir, rank)
    rt = None
    try:
        evidence.emit("start", arguments=vars(args), physical_gpu_ids=[4, 5, 6, 7],
                      script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
        rt = import_runtime(args, rank, local_rank)
        with rt.set_current_vllm_config(rt.config):
            rt.init_distributed_environment(world_size=4, rank=rank, local_rank=local_rank,
                                            timeout=timedelta(seconds=args.timeout_seconds))
            rt.initialize_model_parallel(backend="nccl")
            rt.current_stream()
            from vllm.v1.worker.workspace import init_workspace_manager
            init_workspace_manager(rt.torch.device("cuda", local_rank), num_ubatches=2)
            overlay = load_overlay()
            source_hashes = overlay.install()
            pf = rt.MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=4)
            manager = rt.get_ep_group().device_communicator.all2all_manager
            evidence.emit("initialized", torch_version=rt.torch.__version__, vllm_version=rt.vllm.__version__,
                          gpu_name=rt.torch.cuda.get_device_name(local_rank), manager=type(manager).__name__,
                          parallel_layout="TP1 DP4 EP4", source_hashes=source_hashes, graph_transport="same-stream synchronous fallback",
                          cuda_graph_mode=args.mode, overlay_process_only=True)
            m = args.independent_gemm_m or args.independent_gemm_size
            k = args.independent_gemm_k or args.independent_gemm_size
            n = args.independent_gemm_n or args.independent_gemm_size
            gemm = [rt.torch.ones(shape, dtype=rt.torch.bfloat16, device="cuda")
                    for shape in ((m, k), (k, n), (m, n))]
            with rt.torch.inference_mode():
                for sizes in args.size_matrix:
                    for profile in args.profile_list:
                        for reducer in args.reducer_list:
                            evidence.emit("case_start", sizes=sizes, profile=profile, reducer=reducer)
                            if args.mode in ("eager", "both"):
                                eager_case(rt, args, evidence, pf, sizes, profile, reducer, gemm)
                            if args.mode in ("graph", "both"):
                                graph_case(rt, args, evidence, pf, sizes, profile, reducer, gemm)
                            if args.dbo:
                                dbo_case(rt, args, evidence, pf, sizes, profile, reducer, gemm)
                if args.trace:
                    collect_trace(rt, args, evidence, pf, gemm)
            rt.dist.barrier(group=rt.get_dp_group().cpu_group)
            evidence.emit("complete", status="pass", gpu_numerical_verified=True,
                          model_accuracy_verified=False, formal_workload_score=False, actual_modular_kernel_callbacks=True, capture_transport="same-stream synchronous fallback")
    except BaseException:
        evidence.emit("failure", traceback=traceback.format_exc())
        raise
    finally:
        if rt is not None:
            rt.destroy_model_parallel()
            rt.destroy_distributed_environment()
        evidence.file.close()


if __name__ == "__main__":
    main()
