#!/usr/bin/env python3
"""Run the published 1577.499 tok/s AgentX configuration; default prints the plan."""
import argparse
import copy
import json
import shutil
from pathlib import Path

# Explicit sibling imports also work with isolated Python startup in Docker.
import importlib.util
HERE = Path(__file__).resolve().parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


previous = load('agentx_previous_launcher', 'launch_latest.py')
audit = load('agentx_peak_check', 'verify_peak.py')
old = previous.old
NAME = audit.NAME
CANONICAL = old.CANONICAL


def plan(root, port=8001, run_id=None):
    # Reuse deployment setup only; replace all experiment argv/env with the
    # recorded peak configuration, then apply the same deployment-only changes.
    root = Path(root).resolve()
    deployment = previous.plan(root, port, run_id)
    run = Path(deployment['run_directory'])
    config = json.loads((root / 'results' / NAME / 'effective-config.json').read_text())
    if config != json.loads((root / 'configs' / (NAME + '.json')).read_text()):
        raise ValueError('Peak configuration copies differ')
    result = copy.deepcopy(deployment)
    argv, environment = list(config['argv']), dict(config['environment'])
    required = {'--tensor-parallel-size': '1', '--data-parallel-size': '4',
                '--max-num-seqs': '32', '--max-num-batched-tokens': '8576',
                '--max-model-len': '327680', '--kv-offloading-size': '96',
                '--worker-extension-cls': 'task4_agentx_combo_native_pv.AgentXComboNativePVWorkerExtension',
                '--scheduler-cls': 'task4_agentx_remaining_prefill.RemainingReadyKVPrefillScheduler',
                '--prefix-cache-retention-interval': '4096'}
    for flag, expected in required.items():
        if argv.count(flag) != 1 or argv[argv.index(flag) + 1] != expected:
            raise ValueError('Peak option differs: ' + flag)
    if environment.get('TASK4_ATTENTION_NATIVE_LOAD') != '1':
        raise ValueError('Native PV implementation must be enabled')
    for key in ['CUDA_VISIBLE_DEVICES', 'PYTHONNOUSERSITE', 'PATH', 'LD_LIBRARY_PATH', 'CPATH',
                'LANG', 'TZ', 'TASK4_LAUNCH_GENERATION', 'TASK4_WORKLOAD_SNAPSHOT_ROOT']:
        environment[key] = deployment['environment'][key]
    environment.pop('TASK4_WORKLOAD_GENERATION', None)
    environment.pop('TASK4_WORKLOAD_SNAPSHOT_DIR', None)
    old.option(argv, '--host', '0.0.0.0')
    old.option(argv, '--port', port)
    profiler = json.loads(argv[argv.index('--profiler-config') + 1])
    profiler['torch_profiler_dir'] = str(run / 'profiles')
    old.option(argv, '--profiler-config', json.dumps(profiler))
    transfer = json.loads(argv[argv.index('--kv-transfer-config') + 1])
    tier = transfer['kv_connector_extra_config']['secondary_tiers'][0]
    if (tier['type'] != 'AgentXNegativeProbeFileSystemTierManager'
            or tier['backpressure']['min_free_bytes'] != 64 * 1024**3
            or tier['negative_probe_max'] != 64 or tier['negative_probe_budget_ms'] != 2.0):
        raise ValueError('Peak filesystem settings differ')
    tier['root_dir'] = tier['backpressure']['root_dir'] = str(run / 'shared-kv')
    old.option(argv, '--kv-transfer-config', json.dumps(transfer, separators=(',', ':')))
    result.update(argv=argv, environment=environment, profile='agentx-c64-1577',
                  archived_config=str(CANONICAL / 'results' / NAME / 'effective-config.json'),
                  scope='AgentX C64, 1200-second window',
                  shared_kv_disk_free_reserve_bytes=64 * 1024**3)
    return result


def execute(root, result):
    if (Path(root).resolve() != CANONICAL or not Path('/.dockerenv').is_file()
            or previous.os.environ.get('AGENTX_CANONICAL_CONTAINER') != '1'):
        raise RuntimeError('Execute inside the supplied Docker container')
    audit.verify(root, old.TASK3, dependencies=True)
    if shutil.disk_usage(CANONICAL / 'results').free < 72 * 1024**3:
        raise RuntimeError('At least 72 GiB free disk is required before startup')
    old.execute(root, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE.parent)
    parser.add_argument('--port', type=int, default=8001)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    result = plan(args.root, args.port)
    if args.execute:
        execute(args.root, result)
    else:
        print(json.dumps(dict(result, execute=False, file_check=audit.verify(args.root)), indent=2))
