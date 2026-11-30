#!/usr/bin/env python3
"""Public-API GPU qualification for the task4 dense-indexer wrapper.

This tests complete wrapper calls, not merely the CUDA entry point. It cannot
plant sentinels into a private wrapper allocation: kernel guard coverage remains
in gate_gpu.py. The public allocation contract is checked separately here.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib
import json
import os
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parent
TASK4 = ROOT.parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit('Explicit --execute required')
    physical = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if physical not in ('4', '5', '6', '7'):
        raise ValueError('Select exactly one allowed physical GPU')
    occupied = subprocess.check_output(
        ['nvidia-smi', '-i', physical, '--query-compute-apps=pid', '--format=csv,noheader'],
        text=True).strip()
    if occupied:
        raise RuntimeError('Selected GPU occupied; no service stopped')
    output = Path(args.output).resolve()
    if not output.is_relative_to(TASK4 / 'results') or output.exists():
        raise ValueError('Fresh task4/results path required')
    cache = TASK4 / 'runtime/cache/indexer-ragged-integration-gate'
    for key, suffix in [
        ('TMPDIR', 'tmp'), ('XDG_CACHE_HOME', 'xdg'), ('CUDA_CACHE_PATH', 'cuda'),
        ('DG_JIT_CACHE_DIR', 'deep_gemm'), ('VLLM_CACHE_ROOT', 'vllm'),
        ('TRITON_CACHE_DIR', 'triton'),
    ]:
        folder = cache / suffix
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(folder)
    os.environ['TASK4_RUNTIME'] = '0'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    rec = {
        'schema': 1,
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'physical_gpu': physical,
        'gate_source_sha256': sha(__file__),
        'status': 'initializing', 'passed': False, 'cases': [],
        'scope': 'wrapper API, output lifetime, history isolation, streams and graph',
        'guard_scope': 'public padded storage only; private sentinel guards covered by gate_gpu.py',
        'end_to_end_model_gain_claim': False,
    }

    def save():
        output.write_text(json.dumps(rec, indent=2) + '\n')

    save()
    try:
        import torch
        from vllm.third_party import deep_gemm as dg
        # This direct script directory is importable without patching shared venv.
        integration = importlib.import_module('integration')
        rec['integration_source_sha256'] = sha(ROOT / 'integration.py')
        if (ROOT / 'gpu_launcher.so').exists():
            rec['library_sha256'] = sha(ROOT / 'gpu_launcher.so')
        if torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError('Expected SM120 device')
        torch.manual_seed(7312101)
        torch.cuda.manual_seed_all(7312101)
        original = dg.fp8_fp4_mqa_logits
        ref = integration.make_wrapper(original, variant=0)
        candidate = integration.make_wrapper(original, variant=2)
        stats_getter = getattr(integration, 'get_stats', None)
        rec['stats_before'] = stats_getter() if callable(stats_getter) else None

        def inputs(rows, n, width):
            q = (torch.randn(rows, 64, 128, device='cuda') * .2).to(torch.float8_e4m3fn)
            kv = (torch.randn(n, 128, device='cuda') * .2).to(torch.float8_e4m3fn)
            scales = torch.rand(n, device='cuda') * .4 + .1
            weights = torch.randn(rows, 64, device='cuda') * .03
            half = rows // 2
            starts = torch.cat([
                torch.full((half,), 3), torch.full((rows-half,), n//2+1),
            ]).to(device='cuda', dtype=torch.int32)
            lengths = torch.linspace(max(1, width-127), width-1, rows).to(
                device='cuda', dtype=torch.int32)
            ends = torch.minimum(starts + lengths, torch.full_like(starts, n))
            ends[0] = starts[0]
            return ((q, None), (kv, scales), weights, starts, ends, width)

        def valid_mask(data):
            return torch.arange(data[5], device='cuda')[None, :] < (
                data[4] - data[3])[:, None]

        def call(fn, data, dtype=torch.float32):
            return fn(*data, logits_dtype=dtype)

        def exact(a, b, mask):
            return bool(torch.equal(a[mask], b[mask]))

        def time_api(fn, data):
            # Keep outputs until synchronization so the test cannot accidentally
            # bless a shared scratch output aliased by subsequent invocations.
            for _ in range(3):
                value = call(fn, data)
            torch.cuda.synchronize()
            gpu, host = [], []
            for _ in range(8):
                begin = time.perf_counter()
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                keep = [call(fn, data) for _ in range(3)]
                b.record()
                b.synchronize()
                host.append((time.perf_counter()-begin)*1000/3)
                gpu.append(a.elapsed_time(b)/3)
                del keep
            return {'cuda_event_samples_ms': gpu,
                    'cuda_event_median_ms': statistics.median(gpu),
                    'host_including_sync_samples_ms': host,
                    'host_including_sync_median_ms': statistics.median(host)}

        rec['status'] = 'GPU_running'
        save()
        # Odd M, narrow/nonaligned widths, realistic long context, and the
        # 256-MiB logical output edge are independent from launch-only gating.
        for rows, n, width in [(4288,1073,1073),(4288,4289,4289),(4288,8577,8577),(3912,17153,17153),(1020,65539,65539),(508,131071,131071)]:
            data = inputs(rows, n, width)
            mask = valid_mask(data)
            expected = call(original, data)
            r = call(ref, data)
            value = call(candidate, data)
            torch.cuda.synchronize()
            shape_ok = list(value.shape) == [rows, width]
            same = exact(expected, value, mask)
            ref_same = exact(expected, r, mask)
            case = {
                'rows': rows, 'kv_rows': n, 'max_seqlen_k': width,
                'shape': list(value.shape), 'stride': list(value.stride()),
                'storage_bytes': value.untyped_storage().nbytes(),
                'storage_offset': value.storage_offset(),
                'shape_ok': shape_ok, 'original_reference_exact': ref_same,
                'original_candidate_exact': same,
                'finite': bool(torch.isfinite(value[mask]).all()),
            }
            # The odd-M tile must be backed beyond the public final row.
            # Upstream and candidate can choose distinct but safe row strides.
            required_rows = (rows+1)//2*2
            required_bytes = (value.storage_offset() + required_rows * value.stride(0)) * value.element_size()
            case['padded_storage_sufficient'] = value.untyped_storage().nbytes() >= required_bytes
            if not all([shape_ok, same, ref_same, case['finite'], case['padded_storage_sufficient']]):
                case['passed'] = False
                rec['cases'].append(case)
                save()
                raise RuntimeError('Public API correctness/storage failed')
            # Another independent invocation must not overwrite the retained output.
            retained = value.clone()
            other_data = inputs(rows, n, width)
            other_value = call(candidate, other_data)
            torch.cuda.synchronize()
            case['retained_output_unchanged'] = exact(value, retained, mask)
            case['distinct_output_storage'] = value.data_ptr() != other_value.data_ptr()
            # Mutate only history A's KV; history B must retain identical scores.
            half = rows//2
            before = value.clone()
            data[1][0][:n//2].copy_((torch.randn(n//2, 128, device='cuda')*.35).to(data[1][0].dtype))
            changed = call(candidate, data)
            changed_expected = call(original, data)
            torch.cuda.synchronize()
            hist_b_mask = mask[half:]
            case['history_b_unchanged_after_history_a_kv_write'] = exact(
                changed[half:], before[half:], hist_b_mask)
            case['mutated_history_original_exact'] = exact(changed, changed_expected, mask)
            # Separate streams launch different allocations without hidden global
            # workspace overwrite. Inputs were produced on default stream.
            streams = [torch.cuda.Stream(), torch.cuda.Stream()]
            default = torch.cuda.current_stream()
            stream_values = []
            for stream, batch in zip(streams, [data, other_data]):
                stream.wait_stream(default)
                with torch.cuda.stream(stream):
                    stream_values.append(call(candidate, batch))
            for stream in streams:
                default.wait_stream(stream)
            torch.cuda.synchronize()
            other_expected = call(original, other_data)
            torch.cuda.synchronize()
            case['concurrent_streams_exact'] = (
                exact(stream_values[0], changed_expected, mask) and
                exact(stream_values[1], other_expected, valid_mask(other_data)))
            # API capture must freeze descriptors safely while values and seq
            # lengths at the same addresses remain dynamic across replay.
            for _ in range(3):
                warm = call(candidate, data)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_value = call(candidate, data)
            data[0][0].copy_((torch.randn(rows, 64, 128, device='cuda')*.17).to(data[0][0].dtype))
            data[4][1] = data[3][1] + 7
            graph.replay()
            torch.cuda.synchronize()
            graph_expected = call(original, data)
            torch.cuda.synchronize()
            graph_mask = valid_mask(data)
            case['graph_changed_values_and_ends_exact'] = exact(graph_value, graph_expected, graph_mask)
            case['api_timings'] = {
                'original': time_api(original, data),
                'same_launch_reference_wrapper': time_api(ref, data),
                'fragpair_wrapper': time_api(candidate, data),
            }
            case['passed'] = all(case[k] for k in [
                'shape_ok', 'original_reference_exact', 'original_candidate_exact',
                'finite', 'padded_storage_sufficient', 'retained_output_unchanged',
                'distinct_output_storage', 'history_b_unchanged_after_history_a_kv_write',
                'mutated_history_original_exact', 'concurrent_streams_exact',
                'graph_changed_values_and_ends_exact',
            ])
            rec['cases'].append(case)
            save()
            print(json.dumps({k:v for k,v in case.items() if k != 'api_timings'}), flush=True)
            if not case['passed']:
                raise RuntimeError('Integration lifecycle or isolation gate failed')
            del data, mask, expected, r, value, retained, other_data, other_value
            del before, changed, changed_expected, stream_values, other_expected
            del graph, graph_value, graph_expected, graph_mask, warm
            torch.cuda.synchronize()
        # Unsupported dtype must invoke the original, not reinterpret bf16 output.
        calls = []
        def spy_original(*a, **kw):
            calls.append(str(kw.get('logits_dtype', 'default')))
            return original(*a, **kw)
        fallback = integration.make_wrapper(spy_original, variant=2)
        data = inputs(64, 8192, 4093)
        value = call(fallback, data, torch.bfloat16)
        expected = call(original, data, torch.bfloat16)
        torch.cuda.synchronize()
        rec['unsupported_dtype_fallback'] = {
            'original_called': len(calls) == 1,
            'output_dtype': str(value.dtype),
            'exact': exact(value, expected, valid_mask(data)),
        }
        if not (len(calls) == 1 and value.dtype == torch.bfloat16 and rec['unsupported_dtype_fallback']['exact']):
            raise RuntimeError('Unsupported output dtype did not safely fallback')
        rec['stats_after'] = stats_getter() if callable(stats_getter) else None
        assert all(x['fast_calls']>0 for x in rec['stats_after'][:2]), 'Inactive custom scorer'
        assert all(any(int(k)>0 and v>0 for k,v in x.get('n_mod4',{}).items()) for x in rec['stats_after'][:2]), 'Ragged scorer did not run'
        # Candidate activation still requires counters/source check at service
        # level. A wrapper that always delegates is not proof of kernel use.
        rec['activation_limit'] = 'Inspect wrapper stats and service worker activation separately; API equality alone cannot prove custom kernel executed.'
        rec.update(status='GPU_integration_gate_passed', passed=True)
    except Exception as exc:
        rec.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
