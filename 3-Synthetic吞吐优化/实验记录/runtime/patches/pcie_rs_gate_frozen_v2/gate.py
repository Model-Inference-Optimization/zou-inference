"""Standalone GPU gate; importing this file is CPU-inert.

Launch only after serial ownership checks, e.g. CUDA_VISIBLE_DEVICES=0,1,2,3
python -m torch.distributed.run --standalone --nproc_per_node=4 gate.py --output-dir ...
This is an operator gate, never an official model-throughput score.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import traceback

sys.dont_write_bytecode = True
from contract import HIDDEN, PATTERNS, ROOT, ROWS, WORLD, scalar_value, sensible_fixed_configs, tactic_tuple, validated_request, verify_manifest


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--repeat', type=int, default=40)
    p.add_argument('--samples', type=int, default=3)
    p.add_argument('--tune', action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args(argv)


def metrics(torch, observed, reference):
    a, b = observed.float().reshape(-1), reference.float().reshape(-1)
    finite = bool(torch.isfinite(a).all().item() and torch.isfinite(b).all().item())
    norm = float(torch.linalg.vector_norm(b).item())
    rel = float(torch.linalg.vector_norm(a - b).item()) / max(norm, 1e-12)
    anorm = float(torch.linalg.vector_norm(a).item())
    cosine = float(torch.dot(a, b).item()) / max(anorm * norm, 1e-30) if anorm and norm else (1.0 if torch.equal(a, b) else 0.0)
    return {'finite': finite, 'relative_l2': rel, 'cosine': cosine,
            'max_abs': float((a - b).abs().max().item()),
            'bit_exact': bool(torch.equal(observed.view(torch.int16), reference.view(torch.int16))),
            'strict_allclose': bool(torch.allclose(a, b, rtol=0.01, atol=0.01)),
            'passed': finite and rel <= 0.03 and cosine >= 0.999}


def make_input(torch, rows, rank, generation, pattern, device):
    # Construct every operand on CPU. The oracle sums original BF16 operands in FP32.
    row = torch.arange(WORLD * rows, dtype=torch.int64)[:, None]
    col = torch.arange(HIDDEN, dtype=torch.int64)[None, :]
    code = (row * 13 + col * 7 + generation * 11) % 31 - 15
    inputs = []
    for source in range(WORLD):
        if pattern == 'random':
            bits = (row * 1103515245 + col * 12345 + (source + 1) * 2654435761 + generation * 1013904223) & 0x7fffffff
            x = ((bits % 513) - 256).float() / 64.0
        elif pattern == 'zero':
            x = torch.zeros((WORLD * rows, HIDDEN), dtype=torch.float32)
        elif pattern == 'cancellation':
            x = (torch.full_like(code, 1024).float(), code.float() / 64.0,
                 torch.full_like(code, -1024).float(), code.float() / 32.0)[source]
        elif pattern == 'signed_extreme':
            sign = torch.where((row + col + generation) % 2 == 0, 1.0, -1.0)
            x = sign * (32768.0, -16384.0, 8192.0, -4096.0)[source]
        elif pattern == 'skew':
            x = code.float() / 8.0 if source == generation % WORLD else torch.zeros_like(code, dtype=torch.float32)
        else:
            raise ValueError(pattern)
        inputs.append(x.to(torch.bfloat16).contiguous())
    oracle = torch.stack([x.float() for x in inputs]).sum(0).to(torch.bfloat16)
    oracle = oracle[rank * rows:(rank + 1) * rows].contiguous()
    return inputs[rank].to(device), oracle.to(device)


def collective_assert(dist, group, ok, message):
    flags = [None] * WORLD
    dist.all_gather_object(flags, bool(ok), group=group)
    if not all(flags):
        raise RuntimeError(message + ': ' + str(flags))


def main(argv=None):
    args = parse_args(argv)
    rank = int(os.environ.get('RANK', '-1'))
    local_rank = int(os.environ.get('LOCAL_RANK', '-1'))
    world = int(os.environ.get('WORLD_SIZE', '-1'))
    out = validated_request(args.output_dir, os.environ.get('CUDA_VISIBLE_DEVICES', ''), world, local_rank,
                            ROWS, HIDDEN, args.warmup, args.repeat, args.samples)
    manifest = verify_manifest(Path(__file__).with_name('source-manifest.json'))
    if rank not in range(WORLD):
        raise ValueError('rank contract')
    if os.environ.get('TASK4_RUNTIME') == '1' or any(
        str(ROOT / 'runtime') in entry for entry in os.environ.get('PYTHONPATH', '').split(os.pathsep) if entry
    ):
        raise RuntimeError('use clean PYTHONPATH and no TASK4_RUNTIME model bootstrap for standalone gate')
    # All compiler/tuner caches stay inside this isolated run, even when caller
    # inherits the active service's environment. Do not reuse mutable live caches.
    cache = out / 'cache'
    os.environ.update({
        'PYTHONDONTWRITEBYTECODE': '1',
        'FLASHINFER_WORKSPACE_BASE': str(cache / 'flashinfer'),
        'XDG_CACHE_HOME': str(cache / 'xdg'),
        'TRITON_CACHE_DIR': str(cache / 'triton'),
        'TORCH_EXTENSIONS_DIR': str(cache / 'torch_extensions'),
        'CUDA_CACHE_PATH': str(cache / 'cuda'),
        'VLLM_CACHE_ROOT': str(cache / 'vllm'),
        'B12X_COMPILE_CACHE_DIR': str(cache / 'b12x'),
        'FLASHINFER_LOGLEVEL': '0',
        'VLLM_NO_USAGE_STATS': '1',
        'DO_NOT_TRACK': '1',
    })
    # CUDA imports and initialization only below validated main entry.
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    # Four ranks do not need hundreds of CPU threads for tiny oracle construction.
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    dist.init_process_group('gloo', timeout=timedelta(seconds=180))
    cpu_group = dist.group.WORLD
    startup = [None]
    if rank == 0:
        try:
            if out.exists():
                raise FileExistsError('result directory already exists')
            out.mkdir(parents=False)
            startup[0] = {'ok': True}
        except Exception as e:
            startup[0] = {'ok': False, 'error': type(e).__name__ + ': ' + str(e)}
    dist.broadcast_object_list(startup, src=0, group=cpu_group)
    if not startup[0]['ok']:
        raise RuntimeError(startup[0]['error'])
    result = {'rank': rank, 'local_rank': local_rank, 'passed': False, 'source_pins': manifest,
              'gpu_ids': [0, 1, 2, 3], 'rows': ROWS, 'hidden': HIDDEN, 'world': WORLD,
              'project_tolerance': {'relative_l2': 0.03, 'cosine': 0.999},
              'tests': [], 'timings': [], 'tuning': {}, 'failures': [],
              'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'scope': 'standalone BF16 ReduceScatter gate; no full-model or native DBO-thread qualification'}
    workspaces = []
    completed = False
    try:
        torch.cuda.set_device(local_rank)
        collective_assert(dist, cpu_group, torch.cuda.device_count() == WORLD, 'visible device count differs')
        peer = {str(i): bool(torch.cuda.can_device_access_peer(local_rank, i)) for i in range(WORLD) if i != local_rank}
        result['peer_access'] = peer
        collective_assert(dist, cpu_group, all(peer.values()), 'CUDA peer IPC support required; no system settings changed')
        result['device'] = {'name': torch.cuda.get_device_name(), 'capability': torch.cuda.get_device_capability()}
        # A Gloo bootstrap is what the pinned PyNccl communicator requires.
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
        from flashinfer.comm.pcie_ipc_collectives.reduce_scatter import PcieIpcReduceScatterWorkspace
        from flashinfer.comm.pcie_ipc_collectives import reduce_scatter_policy as policy
        nccl = PyNcclCommunicator(cpu_group, device=torch.device('cuda', local_rank))
        collective_assert(dist, cpu_group, not nccl.disabled, 'NCCL reference communicator unavailable')
        result['nccl_version'] = nccl.nccl_version
        result['nccl_environment'] = {k: os.environ.get(k) for k in (
            'NCCL_PROTO', 'NCCL_MIN_NCHANNELS', 'NCCL_MAX_NCHANNELS', 'NCCL_ALGO')}
        # The FlashInfer tuner uses torch reduce_scatter_tensor on its group;
        # that group must support CUDA tensors. Keep Gloo only for bootstrap/control.
        workspace_group = dist.new_group(ranks=list(range(WORLD)), backend='nccl', timeout=timedelta(seconds=180))
        device = torch.device('cuda', local_rank)
        streams = [torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)]
        # Construct identical workspace sequence on every rank before any capture.
        for lane in range(2):
            workspace = PcieIpcReduceScatterWorkspace(workspace_group, max(ROWS) * HIDDEN, dtype=torch.bfloat16,
                max_blocks=64, tune_batches=ROWS, tune_cache=str(out / f'tuning-lane{lane}.json'))
            workspaces.append(workspace)
        result['workspace_contract'] = 'two independent workspaces on torch NCCL group, one per ordered stream; Gloo bootstrap/control, independent PyNccl reference'
        if args.tune:
            with torch.cuda.stream(streams[0]):
                tuned = workspaces[0].tune([HIDDEN], cache=str(out / 'tuned.json'), warmup=args.warmup, repeat=args.repeat)
            result['tuning'] = {str(k): tactic_tuple(v) for k, v in tuned.items()}
            streams[0].synchronize()
        configs_by_rows = {}
        for rows in ROWS:
            configs = list(sensible_fixed_configs(policy, rows))
            sample, _ = make_input(torch, rows, rank, 0, 'random', device)
            tuned = workspaces[0].tuned_launch_config(sample)
            if tuned is not None and tactic_tuple(tuned) not in {tactic_tuple(c) for c in configs}:
                configs.append(tuned)
            configs_by_rows[rows] = configs
            result['tuning'][f'candidates-{rows}'] = [tactic_tuple(c) for c in configs]
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)

        def reference(inp, output):
            return nccl.reduce_scatter(output, inp)

        def candidate(lane, config, inp, output):
            return workspaces[lane].reduce_scatter(inp, out=output, config=config)

        # Every admitted tactic gets numerical and repeated-self checks on all patterns.
        for rows in ROWS:
            for pattern in PATTERNS:
                for generation in (0, 1):
                    inp, oracle = make_input(torch, rows, rank, generation, pattern, device)
                    before = inp.clone()
                    refs = [torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device) for _ in range(3)]
                    streams[0].wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(streams[0]):
                        for ref in refs:
                            reference(inp, ref)
                    streams[0].synchronize()
                    self_metrics = [metrics(torch, ref, refs[0]) for ref in refs[1:]]
                    ref_oracle = metrics(torch, refs[0], oracle)
                    for ci, config in enumerate(configs_by_rows[rows]):
                        outputs = [torch.empty_like(refs[0]) for _ in range(3)]
                        lane = ci % 2
                        streams[lane].wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(streams[lane]):
                            for output in outputs:
                                candidate(lane, config, inp, output)
                        streams[lane].synchronize()
                        comparisons = [metrics(torch, output, ref) for output in outputs for ref in refs]
                        candidate_oracle = metrics(torch, outputs[0], oracle)
                        immutable = bool(torch.equal(inp.view(torch.int16), before.view(torch.int16)))
                        controlled = pattern in ('zero', 'signed_extreme', 'skew')
                        passed = immutable and all(m['passed'] for m in comparisons) and candidate_oracle['passed']
                        if controlled:
                            passed = passed and candidate_oracle['bit_exact'] and ref_oracle['bit_exact']
                        result['tests'].append({'phase': 'eager', 'rows': rows, 'pattern': pattern, 'generation': generation,
                            'tactic': tactic_tuple(config), 'lane': lane, 'passed': passed, 'input_immutable': immutable,
                            'controlled_bit_exact_required': controlled, 'reference_self': self_metrics,
                            'reference_oracle': ref_oracle, 'candidate_oracle': candidate_oracle,
                            'comparisons': comparisons, 'candidate_self': [metrics(torch, x, outputs[0]) for x in outputs[1:]]})
                    torch.cuda.synchronize()
            # Capture every tactic on both independent lanes, then change the live inputs.
            for ci, config in enumerate(configs_by_rows[rows]):
                inputs = [torch.zeros((WORLD * rows, HIDDEN), dtype=torch.bfloat16, device=device) for _ in range(2)]
                outputs = [torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device) for _ in range(2)]
                refs = [torch.empty_like(outputs[0]) for _ in range(2)]
                graphs = []
                for lane in range(2):
                    streams[lane].wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(streams[lane]):
                        candidate(lane, config, inputs[lane], outputs[lane])
                    streams[lane].synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=streams[lane]):
                        candidate(lane, config, inputs[lane], outputs[lane])
                    graphs.append(graph)
                for generation in (0, 1, 2):
                    for pattern in PATTERNS:
                        pairs = [make_input(torch, rows, rank, generation * 2 + lane, pattern, device) for lane in range(2)]
                        for lane in range(2):
                            streams[lane].wait_stream(torch.cuda.current_stream())
                            with torch.cuda.stream(streams[lane]):
                                inputs[lane].copy_(pairs[lane][0])
                                graphs[lane].replay()
                        # Both independent lanes may overlap; each workspace remains ordered.
                        torch.cuda.synchronize()
                        # Same live input, repeated graph replays must preserve output stability.
                        repeat_snapshots = [[outputs[lane].clone()] for lane in range(2)]
                        torch.cuda.synchronize()
                        for _ in range(2):
                            for lane in range(2):
                                with torch.cuda.stream(streams[lane]):
                                    graphs[lane].replay()
                            torch.cuda.synchronize()
                            for lane in range(2):
                                repeat_snapshots[lane].append(outputs[lane].clone())
                            torch.cuda.synchronize()
                        for lane in range(2):
                            with torch.cuda.stream(streams[lane]):
                                reference(inputs[lane], refs[lane])
                            streams[lane].synchronize()
                            cross = metrics(torch, outputs[lane], refs[lane])
                            oracle = metrics(torch, outputs[lane], pairs[lane][1])
                            immutable = torch.equal(inputs[lane].view(torch.int16), pairs[lane][0].view(torch.int16))
                            controlled = pattern in ('zero', 'signed_extreme', 'skew')
                            passed = cross['passed'] and oracle['passed'] and immutable and (not controlled or oracle['bit_exact'])
                            self_noise = [metrics(torch, snapshot, repeat_snapshots[lane][0]) for snapshot in repeat_snapshots[lane][1:]]
                            passed = passed and all(m['passed'] for m in self_noise)
                            result['tests'].append({'phase': 'graph-changed-input-two-lane', 'rows': rows,
                                'pattern': pattern, 'generation': generation, 'lane': lane, 'tactic': tactic_tuple(config),
                                'passed': passed, 'input_immutable': bool(immutable), 'comparison': cross, 'oracle': oracle,
                                'candidate_self': self_noise})
                            # Eager interleaving uses the same ordered stream/workspace after graph completion.
                            eager = torch.empty_like(outputs[lane])
                            streams[lane].wait_stream(torch.cuda.current_stream())
                            with torch.cuda.stream(streams[lane]):
                                candidate(lane, config, inputs[lane], eager)
                            streams[lane].synchronize()
                            m = metrics(torch, eager, outputs[lane])
                            result['tests'].append({'phase': 'graph-eager-interleave', 'rows': rows, 'lane': lane,
                                'pattern': pattern, 'generation': generation, 'tactic': tactic_tuple(config), 'passed': m['passed'], 'comparison': m})
                del graphs
                torch.cuda.synchronize()
            # CUDA-event latency on fixed inputs; paired forward/reverse order, max rank per sample.
            inp, _ = make_input(torch, rows, rank, 7, 'random', device)
            output = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
            def time_arm(operation):
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)
                with torch.cuda.stream(streams[0]):
                    for _ in range(args.warmup):
                        operation()
                    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(args.repeat):
                        operation()
                    stop.record()
                stop.synchronize()
                local = start.elapsed_time(stop) * 1000.0 / args.repeat
                values = [None] * WORLD
                dist.all_gather_object(values, local, group=cpu_group)
                return {'rank_us': values, 'max_rank_us': max(values)}
            def time_graph_arm(operation):
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)
                with torch.cuda.stream(streams[0]):
                    for _ in range(args.warmup):
                        operation()
                streams[0].synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=streams[0]):
                    for _ in range(args.repeat):
                        operation()
                with torch.cuda.stream(streams[0]):
                    graph.replay()
                streams[0].synchronize()
                start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(streams[0]):
                    start.record()
                    graph.replay()
                    stop.record()
                stop.synchronize()
                local = start.elapsed_time(stop) * 1000.0 / args.repeat
                values = [None] * WORLD
                dist.all_gather_object(values, local, group=cpu_group)
                return {'rank_us': values, 'max_rank_us': max(values), 'captured_calls': args.repeat}
            tactics = configs_by_rows[rows]
            for sample in range(args.samples):
                for reverse in (False, True):
                    order = list(reversed(tactics)) if reverse else tactics
                    for config in order:
                        arms = [('nccl', lambda: reference(inp, output)),
                                ('pcie', lambda c=config: candidate(0, c, inp, output))]
                        if reverse:
                            arms.reverse()
                        entry = {'rows': rows, 'sample': sample, 'reverse': reverse, 'tactic': tactic_tuple(config)}
                        for name, op in arms:
                            entry[name] = time_arm(op)
                            entry[name + '_graph'] = time_graph_arm(op)
                        result['timings'].append(entry)
            torch.cuda.synchronize()
        qualification = [None] * WORLD
        dist.all_gather_object(qualification, all(t['passed'] for t in result['tests']), group=cpu_group)
        result['passed'] = all(qualification)
        result['qualification_by_rank'] = qualification
        if not result['passed']:
            result['failures'].append({'type': 'NumericalQualificationFailure',
                'message': 'At least one preserved numerical/capture case failed; timings remain diagnostic and candidate is not qualified.'})
        completed = True
    except BaseException as e:
        result['failures'].append({'type': type(e).__name__, 'message': str(e), 'traceback': traceback.format_exc()})
        raise
    finally:
        # Preserve rank-local evidence even when a collective failure prevents teardown.
        result['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        (out / f'rank-{rank}.json').write_text(json.dumps(result, indent=2))
        if completed:
            torch.cuda.synchronize()
            for workspace in reversed(workspaces):
                workspace.destroy()
            nccl.destroy()
            dist.destroy_process_group(workspace_group)
            dist.barrier(group=cpu_group)
            if rank == 0:
                ranks = [json.loads((out / f'rank-{r}.json').read_text()) for r in range(WORLD)]
                by_shape = {}
                for rows in ROWS:
                    candidates = []
                    for config in configs_by_rows[rows]:
                        records = [t for t in result['timings'] if t['rows'] == rows and tuple(t['tactic']) == tactic_tuple(config)]
                        median = {key: statistics.median(t[key]['max_rank_us'] for t in records)
                                  for key in ('nccl', 'pcie', 'nccl_graph', 'pcie_graph')}
                        candidates.append({'tactic': tactic_tuple(config), 'median_max_rank_us': median,
                            'eager_speedup': median['nccl'] / median['pcie'],
                            'graph_speedup': median['nccl_graph'] / median['pcie_graph']})
                    by_shape[str(rows)] = sorted(candidates, key=lambda c: c['median_max_rank_us']['pcie_graph'])
                summary = {'passed': all(r['passed'] for r in ranks), 'ranks': len(ranks), 'rows': ROWS,
                    'hidden': HIDDEN, 'test_cases_per_rank': [len(r['tests']) for r in ranks],
                    'source_pins': manifest, 'score': None, 'scope': result['scope'], 'timings': result['timings'],
                    'by_shape': by_shape}
                (out / 'summary.json').write_text(json.dumps(summary, indent=2))
                print(json.dumps({k: v for k, v in summary.items() if k not in ('source_pins', 'timings', 'by_shape')}), flush=True)
            dist.destroy_process_group()
    if not result['passed']:
        raise SystemExit(3)


if __name__ == '__main__':
    main()
