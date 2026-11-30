#!/usr/bin/env python3
"""Recompute and validate pinned Prose artifacts using only the standard library."""
import argparse
import json
import math
from pathlib import Path

PROFILE_SHA = '6f0866116544c8504fb9d3ade43a29854172a2a21af660d24b0c70212b363af0'
RUNNER_SHA = '6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392'
ASSET_SHA = '51a9a7fbc18ce21a79ac0bf197ca5a268ef7811f354fbb3979355ade28b33f6c'


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def token_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def request_errors(row):
    """The pinned runner stores finish and usage, but no explicit SSE DONE flag."""
    errors = []
    if row.get('http_status') != 200:
        errors.append('http_status')
    for key in ('err', 'error', 'error_kind'):
        if row.get(key):
            errors.append(key)
    if row.get('finish') != 'length':
        errors.append('finish')
    if row.get('overflow') is not False:
        errors.append('overflow')
    for key in ('input_usage_known', 'output_usage_known'):
        if row.get(key) is not True:
            errors.append(key)
    if not token_count(row.get('in_tokens')) or row.get('in_tokens', 0) <= 0:
        errors.append('in_tokens')
    if not token_count(row.get('out_tokens')) or not token_count(row.get('target_osl')) or row.get('target_osl', 0) <= 0 or row.get('out_tokens') != row.get('target_osl'):
        errors.append('exact_output')
    if row.get('cache_usage_known') is True and (not token_count(row.get('cached_tokens')) or not token_count(row.get('in_tokens')) or row.get('cached_tokens', 0) > row.get('in_tokens', 0)):
        errors.append('cached_tokens')
    if row.get('window_out_tokens') is not None and (not token_count(row['window_out_tokens']) or not token_count(row.get('out_tokens')) or row['window_out_tokens'] > row.get('out_tokens', 0)):
        errors.append('window_out_tokens')
    if not finite(row.get('start')) or row.get('start', -1) < 0 or not finite(row.get('e2e')) or row.get('e2e', -1) < 0:
        errors.append('timing')
    return errors


def audit(result, rows, expected_loads=None):
    identity = result['benchmark']
    if (identity.get('profile') != 'prose-v1' or identity.get('profile_sha256') != PROFILE_SHA
            or identity.get('runner_sha256') != RUNNER_SHA
            or identity.get('assets_sha256', {}).get('prose/suite.jsonl') != ASSET_SHA):
        raise ValueError('Returned profile/runner/assets differ from the pinned Prose contract')
    errors = []
    if result.get('valid') is not True:
        errors.append('result.valid is not true')
    contract = result['request']
    expected = {'profile': 'prose-v1', 'model': 'deepseek-v4-flash', 'mode': 'concurrency',
                'gpus': 4, 'warmup_s': 30, 'duration_s': 120, 'drain_s': 120,
                'cooldown_s': 10, 'temperature': 0, 'thinking': False, 'output_mode': 'exact', 'seed': 42}
    for key, value in expected.items():
        if contract.get(key) != value:
            errors.append('request contract differs: ' + key)
    points = result['points']
    loads = [point['load'] for point in points]
    if not loads or len(set(loads)) != len(loads):
        raise ValueError('Missing or duplicate point load identities')
    if any(not isinstance(load, str) or not load.startswith('concurrency=') or not load.removeprefix('concurrency=').isdigit() for load in loads):
        raise ValueError('Unexpected concurrency load identity')
    if contract.get('concurrency') != [int(load.split('=', 1)[1]) for load in loads]:
        errors.append('request concurrency differs from returned point loads')
    if expected_loads is not None and loads != expected_loads:
        errors.append('returned loads differ from the submitted C64 point')
    for row in rows:
        if row.get('measured') not in (True, False) or type(row.get('measured')) is not bool or row.get('point') not in loads:
            errors.append('raw request has unknown measured/point identity')
    output = []
    for index, point in enumerate(points):
        formal = [r for r in rows if r.get('measured') is True and r.get('point') == point['load']]
        nonmeasured = [r for r in rows if r.get('measured') is False and r.get('point') == point['load']]
        reasons = [(i, request_errors(r)) for i, r in enumerate(formal)]
        nonmeasured_bad = [request_errors(r) for r in nonmeasured]
        ok = [r for r, (_, why) in zip(formal, reasons) if not why]
        point_errors = []
        if not formal:
            point_errors.append('no formal requests')
        if any('point_index' in r and r['point_index'] != index for r in formal + nonmeasured):
            point_errors.append('raw point_index differs')
        if len(formal) != point.get('requests_sent') or len(ok) != point.get('requests_ok'):
            point_errors.append('raw successful/sent counts differ from summary')
        if point.get('requests_err', len(formal) - len(ok)) != len(formal) - len(ok):
            point_errors.append('raw error count differs from summary')
        if len(ok) != len(formal) or any(nonmeasured_bad):
            point_errors.append('formal or nonmeasured request failed the stream/usage/exact-output contract')
        timing_known = bool(formal) and all(finite(r.get('start')) and finite(r.get('e2e')) and r['start'] >= 0 and r['e2e'] >= 0 for r in formal)
        duration = max(r['start'] + r['e2e'] for r in formal) - min(r['start'] for r in formal) if timing_known else None
        if duration is None or duration <= 0:
            point_errors.append('formal wall duration is missing or nonpositive')
        tokens = sum(r['out_tokens'] for r in ok)
        tps = tokens / duration if duration and duration > 0 else None
        agg = point['agg']
        if tps is None or not finite(agg.get('output_tps')) or not math.isclose(tps, agg['output_tps'], rel_tol=1e-12):
            point_errors.append('recomputed complete-cohort throughput differs')
        known = bool(ok) and all(token_count(r.get('window_out_tokens')) and r['window_out_tokens'] <= r['out_tokens'] for r in ok)
        cache = bool(ok) and all(r.get('cache_usage_known') is True and token_count(r.get('cached_tokens')) for r in ok)
        window = sum(r['window_out_tokens'] for r in ok) / 120 if known else None
        declared_window = agg.get('output_tps_window')
        if window is not None:
            if not finite(declared_window) or not math.isclose(window, declared_window, rel_tol=1e-12):
                point_errors.append('recomputed fixed-window throughput differs')
        elif declared_window is not None:
            point_errors.append('window throughput reported without complete cutoff usage')
        errors.extend(str(point['load']) + ': ' + message for message in point_errors)
        output.append({'load': point['load'], 'formal': len(formal), 'success': len(ok),
                       'nonmeasured': len(nonmeasured), 'formal_errors': len(formal) - len(ok),
                       'nonmeasured_errors': sum(bool(why) for why in nonmeasured_bad),
                       'request_failures': [{'formal_index': i, 'fields': why} for i, why in reasons if why],
                       'output_tokens': tokens, 'complete_cohort_s': duration, 'output_tps': tps,
                       'output_tps_window': window, 'cache_usage_known': cache,
                       'zero_cache_established': cache and all(r['cached_tokens'] == 0 for r in ok)})
    return {'accepted': not errors, 'result_valid': result.get('valid') is True,
            'validation_errors': errors, 'points': output, 'gpu_initialized': False,
            'model_quality_equivalence_established': False}


def audit_directory(directory, expected_loads=None):
    directory = Path(directory)
    result = json.loads((directory / 'result.json').read_text())
    rows = [json.loads(line) for line in (directory / 'requests.jsonl').read_text().splitlines() if line.strip()]
    return audit(result, rows, expected_loads)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args(argv)
    report = audit_directory(args.directory)
    print(json.dumps(report, indent=2))
    return 0 if report['accepted'] else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit('Prose artifact audit failed: ' + str(error))
