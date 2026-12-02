#!/usr/bin/env python3
"""Recompute the published Prose result and its saved component checks."""
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_result import audit_directory

root = Path(__file__).resolve().parents[1]
best = json.loads((root / 'best-result.json').read_text())
folder = root / best['result_directory']
report = audit_directory(folder, ['concurrency=64'])
point, = report['points']

def require(test, message):
    if not test:
        raise SystemExit(message)

require(report['accepted'], 'Saved best failed raw-ledger validation')
for file, key in [('result.json', 'result_sha256'), ('requests.jsonl', 'requests_sha256')]:
    require(hashlib.sha256((folder / file).read_bytes()).hexdigest() == best[key], file + ' SHA mismatch')
for key, value in [('formal', 435), ('success', 435), ('formal_errors', 0),
                   ('nonmeasured', 73), ('nonmeasured_errors', 0), ('output_tokens', 128245)]:
    require(point[key] == value, 'Saved count differs: ' + key)
require(math.isclose(point['output_tps_window'], 115055 / 120, rel_tol=1e-12), 'Window differs')
require(math.isclose(point['output_tps'], 128245 / 132.342102018, rel_tol=1e-12), 'Complete throughput differs')
rows = [json.loads(line) for line in (folder / 'requests.jsonl').read_text().splitlines() if line.strip()]
formal = [r for r in rows if r['measured'] is True]
require(sum(r['in_tokens'] for r in formal) == 5322602, 'Input sum differs')
require(sum(r['cached_tokens'] for r in formal) == 4062976, 'Cache sum differs')
require(sum(r['window_out_tokens'] for r in formal) == 115055, 'Window sum differs')
for field, key in [('output_tps_window', 'output_tps_window'), ('output_tps', 'output_tps_complete')]:
    require(math.isclose(point[field], best[key], rel_tol=1e-12), 'Summary differs: ' + key)
base = folder.parents[1]
for name, count in [('extended-quality.json', 12), ('mixed-canary.json', 4)]:
    values = json.loads((base / name).read_text())
    require(len(values) == count and all(v['known_answer_pass'] for v in values), 'Quality probe differs: ' + name)
component = root / 'archive/task7/results/prose-c64-20261202/int8-g8-r1'
require(json.loads((component / 'exit.json').read_text())['returncode'] == 0, 'Component exit differs')
probe = json.loads((component / 'result.json').read_text())
require(probe['clean_exit'] and probe['phase'] == 'completed', 'Incomplete component result')
numeric = [x['relative_l2'] for x in probe['records'] if 'relative_l2' in x]
require(max(numeric) <= 0.06, 'Component L2 threshold exceeded')
require(all(x['all_rank_hashes_equal'] for x in probe['records'] if 'all_rank_hashes_equal' in x), 'Rank outputs differ')
source = root / 'archive/task7/work/prose-c64-20261202/int8-g8'
require('import int8_transport as transport' in (source / 'sum_op.py').read_text(), 'Actual INT8 import differs')
require('group=8' in (source / 'int8_transport.py').read_text(), 'INT8 block size differs')
other = root / 'archive/task7/results/prose-c64-20261202/ep4-int8-g8-b6144-r1/official/prose-v1'
failed = audit_directory(other, ['concurrency=64'])
require(not failed['accepted'] and failed['points'][0]['formal_errors'] == 1,
        'Budget6144 failure must remain in the published evidence')
require(best['repeat_verified'] is False and best['full_model_quality_verified'] is False,
        'Single-run qualification differs')
print(json.dumps({'saved_evidence_matches': True, 'strict_whole_job_accepted': True,
    'formal_success': 435, 'formal_errors': 0, 'nonmeasured_success': 73,
    'nonmeasured_errors': 0, 'window_output_tokens': 115055, 'window_seconds': 120,
    'output_tps_window': point['output_tps_window'], 'output_tps_complete': point['output_tps'],
    'cache_hit': 4062976 / 5322602, 'known_answer_retrieval': '12/12', 'mixed': '4/4',
    'component_max_relative_l2': max(numeric), 'budget6144_failure_preserved': True,
    'GPU_probed': False, 'new_measurement': False}, indent=2))
