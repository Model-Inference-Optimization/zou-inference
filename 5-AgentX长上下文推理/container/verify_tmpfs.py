#!/usr/bin/env python3
"""Verify the recorded 1632.767 tok/s source tree and request ledger."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = 'agentx-2000-tmpfs384-swa4096-20261130T081314Z-069fdd15'
JOB = '00efe5be0761442d9f91bf52a3bc9102'
GIB = 1024 ** 3
spec = importlib.util.spec_from_file_location('agentx_previous_peak_audit', HERE / 'verify_peak.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
base = previous.base
require = previous.require


def verify(root, task3=base.TASK3, dependencies=False):
    root = Path(root).resolve()
    previous.verify(root, task3, dependencies)
    manifest = json.loads((root / 'tmpfs-source-manifest.json').read_text())
    require(manifest['run'] == NAME and manifest['job_id'] == JOB, 'Source manifest identity differs')
    source_map = {}
    for row in manifest['files']:
        path = base.inside(root, row['path'])
        require(path.is_file() and path.stat().st_size == row['bytes']
                and base.digest(path) == row['sha256'], 'Source differs: ' + row['path'])
        source_map[row['source']] = (path, row['sha256'])
        source = Path(row['source'])
        if dependencies and source.is_relative_to(base.TASK3):
            installed = Path(task3) / source.relative_to(base.TASK3)
            require(installed.is_file() and base.digest(installed) == row['sha256'],
                    'Installed dependency differs: ' + str(source))
    run = root / 'results' / NAME
    raw_config = (run / 'effective-config.json').read_bytes()
    require(raw_config == (root / 'configs' / (NAME + '.json')).read_bytes(), 'Configuration copies differ')
    measured_sources = json.loads((run / 'source-manifest.json').read_text())
    for source, (_, expected) in source_map.items():
        if source in measured_sources:
            require(measured_sources[source] == expected, 'Measured source pin differs: ' + source)
    overlay = root / 'work/agentx-c64-gpu0123-20261130/tmpfs384-v1'
    pins = json.loads((overlay / 'source-pins.json').read_text())
    for relative, expected in pins['candidate'].items():
        require(base.digest(base.inside(overlay, relative)) == expected, 'Tmpfs source pin differs: ' + relative)
    native_prefix = base.TASK3 / 'runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm'
    for relative, expected in pins['vllm'].items():
        require(source_map[str(native_prefix / relative)][1] == expected,
                'Tmpfs native source missing: ' + relative)
    for module_name, expected in pins['loaded_modules'].items():
        matches = [value for key, value in source_map.items() if key.endswith('/' + module_name + '.py')]
        require(bool(matches) and all(value[1] == expected for value in matches),
                'Tmpfs parent source differs: ' + module_name)
    config = json.loads(raw_config)
    argv = config['argv']
    tier, = json.loads(argv[argv.index('--kv-transfer-config') + 1])['kv_connector_extra_config']['secondary_tiers']
    require(tier['type'] == 'OwnTmpfsNegativeFileSystemTierManager'
            and tier['backpressure']['file_cap_bytes'] == 364 * GIB
            and tier['backpressure']['min_free_bytes'] == 16 * GIB,
            'Tmpfs capacity configuration differs')
    require(argv[argv.index('--prefix-cache-retention-interval') + 1] == '4096',
            'Prefix retention differs')
    directory = run / 'agentx-c64-01'
    before = json.loads((directory / 'service-lock.json').read_text())
    require(before == json.loads((directory / 'service-lock-after.json').read_text()),
            'Service identity changed during measurement')
    for key, filename in [('config_sha256', 'effective-config.json'),
                          ('source_manifest_sha256', 'source-manifest.json')]:
        require(base.digest(run / filename) == before[key], 'Measurement source identity differs')
    artifacts = json.loads((directory / 'artifact-manifest.json').read_text())
    require(len(artifacts) == 8 and {row['name'] for row in artifacts} == previous.ARTIFACTS,
            'Expected eight benchmark artifacts')
    for row in artifacts:
        path = directory / row['name']
        require(path.stat().st_size == row['bytes'] and base.digest(path) == row['stored_sha256'],
                'Benchmark artifact differs: ' + row['name'])
    status = json.loads((directory / 'terminal-or-latest-status.json').read_text())
    require(status['id'] == JOB and status['status'] == 'completed', 'Job identity differs')
    result = json.loads((directory / 'result.json').read_text())
    require(result['valid'] is True and all(previous.client.contract(result, 'c64').values()),
            'Benchmark parameters differ')
    rows = [json.loads(line) for line in (directory / 'requests.jsonl').read_text().splitlines() if line.strip()]
    require(all(type(row.get('measured')) is bool and row.get('point') == 'concurrency=64' for row in rows),
            'Unknown request scope')
    formal = [row for row in rows if row['measured']]
    warm = [row for row in rows if not row['measured']]
    require(len(formal) == 2329 and len(warm) == 719, 'Request counts differ')
    for row in rows:
        require(row.get('http_status') == 200 and not row.get('err') and not row.get('error')
                and not row.get('error_kind') and row.get('finish') == 'length'
                and not row.get('overflow') and row.get('out_tokens') == row.get('target_osl'),
                'Request completion differs')
    require(all(all(row.get(key) is True for key in ['input_usage_known', 'output_usage_known', 'cache_usage_known'])
                and type(row.get('window_out_tokens')) is int
                and 0 <= row['window_out_tokens'] <= row['out_tokens'] for row in formal), 'Measured usage missing')
    window_tokens = sum(row['window_out_tokens'] for row in formal)
    output_tokens = sum(row['out_tokens'] for row in formal)
    wall = max(row['start'] + row['e2e'] for row in formal) - min(row['start'] for row in formal)
    point, = result['points']
    require(point['requests_sent'] == 2329 and point['requests_ok'] == 2329
            and point['requests_err'] == 0, 'Summary request counts differ')
    require(window_tokens == 1959320
            and math.isclose(window_tokens / 1200, point['agg']['output_tps_window'], rel_tol=1e-12)
            and math.isclose(output_tokens / wall, point['agg']['output_tps'], rel_tol=1e-12),
            'Throughput differs from request ledger')
    for relative in ['sharedfs-combo-replay/qualification.json', 'negative-cold-gate/qualification.json']:
        require(json.loads((run / relative).read_text())['passed'] is True,
                'Output comparison differs: ' + relative)
    return {'passed': True, 'job_id': JOB, 'source_files_checked': len(manifest['files']),
            'installed_dependencies_checked': dependencies, 'formal_requests': len(formal),
            'successful_requests': len(formal), 'nonmeasured_requests': len(warm),
            'window_tokens': window_tokens, 'window_s': 1200, 'window_tok_s': window_tokens / 1200,
            'output_tokens': output_tokens, 'complete_s': wall, 'complete_tok_s': output_tokens / wall,
            'cache_hit': sum(row['cached_tokens'] for row in formal) / sum(row['in_tokens'] for row in formal),
            'GPU_probed': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE.parent)
    parser.add_argument('--task3-root', type=Path, default=base.TASK3)
    parser.add_argument('--dependencies', action='store_true')
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.task3_root, args.dependencies), indent=2))
