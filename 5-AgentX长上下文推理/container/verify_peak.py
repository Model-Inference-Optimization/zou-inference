#!/usr/bin/env python3
"""Check the 1577.499 tok/s AgentX source files and request accounting."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = 'agentx-2000-negative-pv64-20261130T050933Z-ec1cc55d'
JOB = 'a456ecf831c84470b4edad93334ee14e'
ARTIFACTS = {'result.json', 'runner.json', 'requests.jsonl', 'runner.log',
             'report.html', 'chart.png', 'config.toml', 'benchmark.json'}


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


previous = module('agentx_previous_result', 'verify_latest.py')
client = module('agentx_benchmark_client', 'bench_remote.py')
base = previous.base


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root, task3=base.TASK3, dependencies=False):
    root = Path(root).resolve()
    previous.verify(root, task3, dependencies)
    manifest = json.loads((root / 'peak-source-manifest.json').read_text())
    source_map = {}
    external = []
    for row in manifest['files']:
        path = base.inside(root, row['path'])
        require(path.is_file() and path.stat().st_size == row['bytes']
                and base.digest(path) == row['sha256'], 'Source changed: ' + row['path'])
        source_map[row['source']] = path
        source = Path(row['source'])
        if source.is_relative_to(base.TASK3):
            if dependencies:
                installed = Path(task3) / source.relative_to(base.TASK3)
                require(installed.is_file() and base.digest(installed) == row['sha256'],
                        'Installed dependency differs: ' + str(source))
            else:
                external.append(str(source))
    attention = root / 'runtime/patches/task4_attention_second'
    attention_manifest = json.loads((attention / 'manifest.json').read_text())
    for relative, expected in attention_manifest['candidate_sha256'].items():
        require(base.digest(base.inside(attention, relative)) == expected,
                'Attention source differs: ' + relative)
    for relative, expected in attention_manifest['upstream_sha256'].items():
        source = str(Path(attention_manifest['upstream']) / relative)
        require(source in source_map and base.digest(source_map[source]) == expected,
                'Missing FlashInfer dependency: ' + relative)
    gate = root / 'results/attention-native-load-screen-20261121T080326Z/gate.json'
    require(base.digest(gate) == '655809cb7c975629c1e9a65423a4be8807f10dfbbaac69f56b38838719d9c677',
            'Attention numerical test differs')
    run = root / 'results' / NAME
    require((run / 'effective-config.json').read_bytes() == (root / 'configs' / (NAME + '.json')).read_bytes(),
            'Service configuration copies differ')
    directory = run / 'agentx-c64-01'
    lock = json.loads((directory / 'service-lock.json').read_text())
    require(lock == json.loads((directory / 'service-lock-after.json').read_text()),
            'Service changed during measurement')
    for key, filename in [('config_sha256', 'effective-config.json'),
                          ('source_manifest_sha256', 'source-manifest.json')]:
        require(base.digest(run / filename) == lock[key], 'Measurement source identity differs')
    artifacts = json.loads((directory / 'artifact-manifest.json').read_text())
    require(len(artifacts) == 8 and {row['name'] for row in artifacts} == ARTIFACTS,
            'Expected the eight benchmark artifacts')
    for row in artifacts:
        path = directory / row['name']
        require(path.stat().st_size == row['bytes'] and base.digest(path) == row['stored_sha256'],
                'Benchmark artifact differs: ' + row['name'])
    status = json.loads((directory / 'terminal-or-latest-status.json').read_text())
    require(status['id'] == JOB and status['status'] == 'completed', 'Job identity differs')
    result = json.loads((directory / 'result.json').read_text())
    require(result['valid'] is True and all(client.contract(result, 'c64').values()),
            'Benchmark parameters differ')
    rows = [json.loads(line) for line in (directory / 'requests.jsonl').read_text().splitlines()
            if line.strip()]
    require(all(type(row.get('measured')) is bool and row.get('point') == 'concurrency=64'
                for row in rows), 'Unknown request scope')
    formal = [r for r in rows if r['measured']]
    warm = [r for r in rows if not r['measured']]
    success = [r for r in formal if not r.get('err')]
    require(len(formal) == 2287 and len(success) == 2284 and len(warm) == 719,
            'Measured request counts differ')
    require(all(not r.get('err') for r in warm), 'Warmup request counts differ')
    for row in success + warm:
        require(row.get('http_status') == 200 and not row.get('error') and not row.get('error_kind')
                and row.get('finish') == 'length' and not row.get('overflow')
                and row.get('out_tokens') == row.get('target_osl'), 'Incomplete successful request')
    require(all(all(r.get(k) is True for k in
                    ['input_usage_known', 'output_usage_known', 'cache_usage_known'])
                and type(r.get('window_out_tokens')) is int
                and 0 <= r['window_out_tokens'] <= r['out_tokens'] for r in success),
            'Missing measured usage')
    window_tokens = sum(r['window_out_tokens'] for r in success)
    output_tokens = sum(r['out_tokens'] for r in success)
    wall = max(r['start'] + r['e2e'] for r in formal) - min(r['start'] for r in formal)
    point = result['points'][0]
    require(point['requests_sent'] == len(formal) and point['requests_ok'] == len(success)
            and point['requests_err'] == len(formal) - len(success), 'Summary counts differ')
    require(window_tokens == 1892999
            and math.isclose(window_tokens / 1200, point['agg']['output_tps_window'], rel_tol=1e-12)
            and math.isclose(output_tokens / wall, point['agg']['output_tps'], rel_tol=1e-12),
            'Throughput differs from request ledger')
    for relative in ['sharedfs-combo-replay/qualification.json', 'negative-cold-gate/qualification.json']:
        require(json.loads((run / relative).read_text())['passed'] is True,
                'Output comparison did not pass: ' + relative)
    return {'passed': True, 'job_id': JOB, 'source_files_checked': len(manifest['files']),
            'attention_sources_checked': len(attention_manifest['candidate_sha256']),
            'flashinfer_dependencies_checked': len(attention_manifest['upstream_sha256']),
            'installed_dependencies_checked': dependencies,
            'external_dependencies': len(external), 'formal_requests': len(formal),
            'successful_requests': len(success), 'request_errors': len(formal) - len(success),
            'success_rate': len(success) / len(formal), 'nonmeasured_requests': len(warm),
            'window_tokens': window_tokens, 'window_s': 1200,
            'window_tok_s': window_tokens / 1200, 'output_tokens': output_tokens,
            'complete_s': wall, 'complete_tok_s': output_tokens / wall,
            'cache_hit': sum(r['cached_tokens'] for r in success) / sum(r['in_tokens'] for r in success),
            'GPU_probed': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE.parent)
    parser.add_argument('--task3-root', type=Path, default=base.TASK3)
    parser.add_argument('--dependencies', action='store_true')
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.task3_root, args.dependencies), indent=2))
