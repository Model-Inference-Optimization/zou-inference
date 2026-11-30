#!/usr/bin/env python3
"""Launch the recorded 1632.767 tok/s AgentX tmpfs configuration."""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import uuid

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


previous = load('agentx_file_tier_launcher', HERE / 'launch_peak.py')
audit = load('agentx_tmpfs_audit', HERE / 'verify_tmpfs.py')
old = previous.old
CANONICAL = old.CANONICAL
WORK = CANONICAL / 'work/agentx-c64-gpu0123-20261130'
OVERLAY = WORK / 'tmpfs384-v1'
NAME = audit.NAME
GIB = 1024 ** 3


def plan(root, port=8001, run_id=None):
    root = Path(root).resolve()
    run_id = run_id or 'agentx-2000-published-' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    if not run_id.startswith('agentx-2000-'):
        raise ValueError('Run ID must start with agentx-2000-')
    deployment = previous.plan(root, port, run_id)
    config = json.loads((root / 'configs' / (NAME + '.json')).read_text())
    if config != json.loads((root / 'results' / NAME / 'effective-config.json').read_text()):
        raise ValueError('Recorded tmpfs configuration copies differ')
    argv, environment = list(config['argv']), dict(config['environment'])
    expected = {'--tensor-parallel-size': '1', '--data-parallel-size': '4',
                '--max-num-seqs': '32', '--max-num-batched-tokens': '8576',
                '--max-model-len': '327680', '--kv-offloading-size': '96',
                '--prefix-cache-retention-interval': '4096',
                '--worker-extension-cls': 'task4_agentx_combo_native_pv.AgentXComboNativePVWorkerExtension',
                '--scheduler-cls': 'task4_agentx_remaining_prefill.RemainingReadyKVPrefillScheduler'}
    for flag, value in expected.items():
        if argv.count(flag) != 1 or argv[argv.index(flag) + 1] != value:
            raise ValueError('Recorded tmpfs option differs: ' + flag)
    for key, value in {'TASK4_ATTENTION_NATIVE_LOAD': '1', 'TASK4_AGENTX_NEW_WORK_WEIGHT': '4',
                       'TASK3_SPEC_TOKENS': '5'}.items():
        if environment.get(key) != value:
            raise ValueError('Recorded worker setting differs: ' + key)
    if any(any(s in k.upper() for s in ['API_KEY', 'API_TOKEN', 'AUTH_TOKEN', 'PASSWORD', 'SECRET']) for k in environment):
        raise ValueError('Unexpected credential in tuning environment')
    if environment['PYTHONPATH'].split(':')[0] != str(OVERLAY):
        raise ValueError('Recorded tmpfs overlay path differs')
    run = Path(deployment['run_directory'])
    mount = WORK / 'tmpfs' / run_id / 'shared-kv'
    for key in ['CUDA_VISIBLE_DEVICES', 'PYTHONNOUSERSITE', 'PATH', 'LD_LIBRARY_PATH',
                'CPATH', 'LANG', 'TZ', 'TASK4_LAUNCH_GENERATION', 'TASK4_WORKLOAD_SNAPSHOT_ROOT']:
        environment[key] = deployment['environment'][key]
    environment.pop('TASK4_WORKLOAD_GENERATION', None)
    environment.pop('TASK4_WORKLOAD_SNAPSHOT_DIR', None)
    old.option(argv, '--host', '0.0.0.0')
    old.option(argv, '--port', port)
    profiler = json.loads(argv[argv.index('--profiler-config') + 1])
    profiler['torch_profiler_dir'] = str(run / 'profiles')
    old.option(argv, '--profiler-config', json.dumps(profiler))
    transfer = json.loads(argv[argv.index('--kv-transfer-config') + 1])
    tier, = transfer['kv_connector_extra_config']['secondary_tiers']
    pressure = tier['backpressure']
    if (tier['type'] != 'OwnTmpfsNegativeFileSystemTierManager'
            or tier['module_path'] != 'task4_agentx_own_tmpfs'
            or pressure['backpressure_cls'] != 'task4_agentx_own_tmpfs.OwnTmpfsCapacityDetector'
            or pressure['file_cap_bytes'] != 364 * GIB or pressure['min_free_bytes'] != 16 * GIB
            or pressure['block_bytes'] != 1003520
            or tier['negative_probe_max'] != 64 or tier['negative_probe_budget_ms'] != 2.0):
        raise ValueError('Recorded tmpfs tier geometry differs')
    tier['root_dir'] = pressure['root_dir'] = str(mount)
    pressure['run_id'] = run_id
    old.option(argv, '--kv-transfer-config', json.dumps(transfer, separators=(',', ':')))
    # Compile caches are generation-specific while the pinned source paths stay fixed.
    for key in ['TMPDIR', 'XDG_CACHE_HOME', 'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR',
                'CUDA_CACHE_PATH', 'VLLM_CACHE_ROOT', 'FLASHINFER_WORKSPACE_BASE',
                'TASK3_FLASHINFER_WORKSPACE_BASE']:
        environment[key] = str(CANONICAL / 'runtime/cache/published-runs' / run_id / key.lower())
    return dict(deployment, argv=argv, environment=environment, profile='agentx-c64-1632',
                archived_config=str(CANONICAL / 'results' / NAME / 'effective-config.json'),
                tmpfs_root=str(mount), tmpfs_mount_bytes=384 * GIB,
                tmpfs_file_cap_bytes=364 * GIB, required_host_available_bytes=1056 * GIB,
                host_memory_requirement='384GiB primary + 384GiB tmpfs + 288GiB headroom',
                shared_kv_disk_free_reserve_bytes=0,
                scope='AgentX C64, 1200-second window')


def execute(root, result):
    if (Path(root).resolve() != CANONICAL or not Path('/.dockerenv').is_file()
            or os.environ.get('AGENTX_CANONICAL_CONTAINER') != '1'):
        raise RuntimeError('Execute inside the supplied Docker container')
    audit.verify(root, old.TASK3, dependencies=True)
    # The Docker caller supplies this fresh tmpfs mount; the launcher never mounts.
    sys.path.insert(0, str(OVERLAY))
    try:
        preflight = load('agentx_tmpfs_launch_capacity', OVERLAY / 'task4_agentx_tmpfs_preflight.py')
        guard = load('agentx_tmpfs_launch_owner', OVERLAY / 'task4_agentx_tmpfs_guard.py')
        snapshot = preflight.snapshot('self', result['tmpfs_root'])
        admission = preflight.admission(snapshot, mount_gib=384, new_primary_gib=384)
        if not admission['passed']:
            raise RuntimeError('Need 1056 GiB available in host and visible memory cgroups')
        root_path = Path(result['tmpfs_root'])
        guard.mounted(root_path, result['environment']['TASK4_LAUNCH_GENERATION'])
        if any(root_path.iterdir()):
            raise RuntimeError('Use a fresh empty tmpfs mount for this run')
        result['tmpfs_admission'] = admission
        receipt_hash = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
        result['tmpfs_owner'] = guard.prepare(root_path,
            result['environment']['TASK4_LAUNCH_GENERATION'], mount_bytes=384 * GIB,
            file_cap_bytes=364 * GIB, block_bytes=1003520, config_sha=receipt_hash)
    finally:
        sys.path.pop(0)
    old.execute(root, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE.parent)
    parser.add_argument('--port', type=int, default=8001)
    parser.add_argument('--run-id')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    result = plan(args.root, args.port, args.run_id)
    if args.execute:
        execute(args.root, result)
    else:
        print(json.dumps(dict(result, execute=False, file_check=audit.verify(args.root)), indent=2))
