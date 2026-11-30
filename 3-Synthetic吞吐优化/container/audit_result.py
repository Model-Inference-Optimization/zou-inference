#!/usr/bin/env python3
"""Audit a saved official Synthetic C64 result; no network, writes or GPU use."""
import argparse
import json
import math
from pathlib import Path

PROFILE_SHA = '827e3f91f5f3279efe253243364a38c836112fe48f501eb1f48aa045024cbaaf'
RUNNER_SHA = '6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392'
PARAMETERS = {
    'suite': 'synthetic', 'mode': 'concurrency', 'concurrency': [64],
    'duration_s': 120.0, 'warmup_s': 30.0, 'drain_s': 120.0,
    'cooldown_s': 10.0, 'input_tokens': 4096, 'output_tokens': 1024,
    'continuous_usage': True, 'shared_prefix': 0.0, 'output_mode': 'exact',
    'thinking': False, 'temperature': 0.0, 'seed': 42,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def audit_data(result, rows):
    require(result.get('valid') is True, 'Result is not valid')
    identity = result.get('benchmark', {})
    require(identity.get('profile') == 'synthetic-v1'
            and identity.get('profile_sha256') == PROFILE_SHA
            and identity.get('runner_sha256') == RUNNER_SHA
            and identity.get('assets_sha256') == {}, 'Profile/runner/assets changed')
    params = identity.get('parameters', {})
    require(all(params.get(k) == v for k, v in PARAMETERS.items()),
            'Synthetic C64 measurement parameters changed')
    points = result.get('points', [])
    require(len(points) == 1 and points[0].get('load') == 'concurrency=64',
            'Expected one C64 point')
    point = points[0]
    require(bool(rows), 'Empty request ledger')
    for i, row in enumerate(rows):
        require(type(row.get('measured')) is bool
                and row.get('point') == 'concurrency=64', f'Unknown row scope: {i}')
        require(row.get('http_status') == 200
                and not any(row.get(k) for k in ('err', 'error', 'error_kind', 'overflow'))
                and row.get('finish') == 'length', f'Failed/incomplete request: {i}')
        require(all(row.get(k) is True for k in
                    ('input_usage_known', 'output_usage_known', 'cache_usage_known')),
                f'Unknown token usage: {i}')
        require(all(type(row.get(k)) is int and row[k] == v for k, v in
                    {'in_tokens': 4100, 'out_tokens': 1024,
                     'target_osl': 1024, 'cached_tokens': 0}.items()),
                f'4100-input/1024-output/cache-zero contract changed: {i}')
        require(number(row.get('start')) and row['start'] >= 0
                and number(row.get('e2e')) and row['e2e'] > 0,
                f'Invalid request timing: {i}')
    formal = [r for r in rows if r['measured']]
    nonmeasured = [r for r in rows if not r['measured']]
    require(bool(formal), 'No formal requests')
    require(point.get('requests_sent') == len(formal)
            and point.get('requests_ok') == len(formal)
            and point.get('requests_err') == 0, 'Request counts disagree with ledger')
    require(all(type(r.get('window_out_tokens')) is int
                and 0 <= r['window_out_tokens'] <= r['out_tokens'] for r in formal),
            'Missing or invalid cutoff token counts')
    wall = max(r['start'] + r['e2e'] for r in formal) - min(r['start'] for r in formal)
    require(wall > 0, 'Invalid formal time span')
    tokens = sum(r['out_tokens'] for r in formal)
    window_tokens = sum(r['window_out_tokens'] for r in formal)
    full_tps, window_tps = tokens / wall, window_tokens / 120
    aggregate = point.get('agg', {})
    for name, expected in [('output_tps', full_tps), ('output_tps_window', window_tps)]:
        require(number(aggregate.get(name))
                and math.isclose(aggregate[name], expected, rel_tol=1e-8),
                f'Raw accounting disagrees with {name}')
    return {'accepted': True, 'formal_success': len(formal),
            'nonmeasured_success': len(nonmeasured), 'failures': 0,
            'input_tokens_each': 4100, 'output_tokens_each': 1024,
            'cached_tokens_each': 0, 'output_tokens': tokens,
            'window_output_tokens': window_tokens, 'window_s': 120,
            'complete_s': wall, 'output_tps_window': window_tps,
            'output_tps': full_tps, 'GPU_probed': False,
            'model_quality_equivalence_established': False}


def audit(directory):
    directory = Path(directory)
    result = json.loads((directory / 'result.json').read_text())
    rows = [json.loads(line) for line in (directory / 'requests.jsonl').read_text().splitlines()
            if line.strip()]
    return audit_data(result, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory), indent=2))
