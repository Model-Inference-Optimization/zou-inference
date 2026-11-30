#!/usr/bin/env python3
"""Archive-driven container launcher. Defaults to a CPU-only dry run."""
import argparse
import datetime as dt
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import uuid
import importlib.util
_audit_spec = importlib.util.spec_from_file_location('c128_archive_audit', Path(__file__).with_name('verify_archive.py'))
_audit = importlib.util.module_from_spec(_audit_spec)
_audit_spec.loader.exec_module(_audit)
verify_archive, RUN, SERVICE, digest = _audit.verify_archive, _audit.RUN, _audit.SERVICE, _audit.digest

CANONICAL = Path('/home/zoujiarui/aiinfra/task3')
MODEL = Path('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731')
VENV = CANONICAL / 'runtime/venvs/vllm-nightly-be47189f3'
WRAPPER = CANONICAL / 'runtime/patches/balanced_k4_20261115/vllm-wrapper.sh'
ENV_SOURCES = [
    'runtime/patches/execution_pipeline_20261114/candidate.env.sh',
    'runtime/patches/phase_execution_20261114/candidate.env.sh',
    'runtime/patches/reuse_fusion_20261114/candidate.env.sh',
    'runtime/patches/balanced_k4_packet_20261115/launch.sh',
]
EXPECTED = {'vllm': '0.34.0rc1.dev302+gbe47189f3', 'torch': '2.14.0',
            'flashinfer-python': '0.7.3', 'b12x': '1.5.1', 'triton': '3.8.0'}
NAME = re.compile(r'TASK3_[A-Z0-9_]+\Z')


def read_json(path):
    return json.loads(path.read_text())


def parse_declared_env(root):
    """Interpret only literal TASK3 exports from four pinned files; never run shell."""
    result = {}
    for relative in ENV_SOURCES:
        for raw in (root / relative).read_text().splitlines():
            raw = raw.strip()
            if not raw.startswith('export TASK3_'):
                continue
            words = shlex.split(raw, posix=True, comments=True)
            if len(words) != 2 or '=' not in words[1]:
                raise ValueError('Unsupported environment assignment in ' + relative)
            key, value = words[1].split('=', 1)
            if not NAME.fullmatch(key) or '\n' in value or '\x00' in value:
                raise ValueError('Invalid declared environment key/value')
            # The saved K4 launcher defines root before these quoted literals.
            value = value.replace('${root}', str(CANONICAL)).replace('$root', str(CANONICAL))
            if '$' in value or '`' in value:
                raise ValueError('Unevaluated shell expression for ' + key)
            result[key] = value
    return result


def option(command, flag, value):
    if command.count(flag) != 1:
        raise ValueError('Expected exactly one ' + flag)
    command[command.index(flag) + 1] = str(value)


def plan(root, port=8001):
    root = Path(root).resolve()
    if not 1024 <= port <= 65535:
        raise ValueError('Use a nonprivileged port 1024..65535')
    base = root / 'results/service-runs' / SERVICE
    combination = read_json(base / 'combination.json')
    command = shlex.split((base / 'command.txt').read_text(), posix=True)
    if command[:3] != [str(WRAPPER), 'serve', str(MODEL)]:
        raise ValueError('Unexpected archived command entrypoint/model')
    if '--scheduler-cls' in command or any('\x00' in word for word in command):
        raise ValueError('Wrapper must own scheduler selection')
    if combination['additional_settings']['worker_extension_cls'] != 'balanced_k4_packet_20261115.extension.BalancedK4PacketWorkerExtension':
        raise ValueError('Archived extension changed')
    declared = parse_declared_env(root)
    for key, value in combination['overlay_flags'].items():
        if not NAME.fullmatch(key) or not isinstance(value, str):
            raise ValueError('Unknown combination environment field')
        if key in declared and declared[key] != value:
            raise ValueError('Combination/source environment disagree: ' + key)
        declared[key] = value
    nccl = combination['additional_settings']['nccl_controls']
    if nccl != {'NCCL_PROTO': 'Simple', 'NCCL_MIN_NCHANNELS': '16', 'NCCL_MAX_NCHANNELS': '16'}:
        raise ValueError('Archived NCCL controls changed')
    env = {'HOME': '/root', 'LANG': 'C.UTF-8', 'TZ': 'UTC'}
    # Retain CUDA toolkit loader paths supplied by the image, never task tuning.
    env['LD_LIBRARY_PATH'] = '/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64'
    env.update(declared)
    env.update(nccl)
    env['TASK3_LAUNCH_DRY_RUN'] = '0'
    env.update({
        'PATH': str(VENV / 'bin') + ':/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
        'PYTHONPATH': str(CANONICAL / 'runtime') + ':' + str(CANONICAL / 'runtime/patches'),
        'PYTHONNOUSERSITE': '1', 'CUDA_VISIBLE_DEVICES': '0,1,2,3',
        'CUDA_MODULE_LOADING': 'EAGER', 'VLLM_DEEP_GEMM_WARMUP': 'full',
        'VLLM_USE_V2_MODEL_RUNNER': '1', 'VLLM_DBO_COMM_SMS': '0',
        'VLLM_ENGINE_READY_TIMEOUT_S': '1800', 'VLLM_SERVER_DEV_MODE': '1',
        'VLLM_SPARSE_INDEXER_MAX_LOGITS_MB': '512',
        'FLASHINFER_WORKSPACE_BASE': str(CANONICAL / 'runtime/cache/fulltile-gate'),
        'CPATH': '/usr/include/python3.12:/usr/include',
    })
    option(command, '--host', '0.0.0.0')
    option(command, '--port', port)
    # Export-only record does not execute old launch.sh or its GPU4..7 checks.
    return {'command': command, 'environment': env, 'declared_environment_sources': ENV_SOURCES,
            'archived_service': SERVICE, 'port': port, 'container_gpu_ids': [0, 1, 2, 3],
            'host_publish_requirement': '127.0.0.1 only', 'gpu_probed': False}


def model_readonly():
    """Require a dedicated read-only model mount, not copied image weights."""
    escaped = str(MODEL).replace(' ', r'\040')
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        parts = line.split()
        if len(parts) > 6 and parts[4] == escaped and 'ro' in parts[5].split(','):
            return True
    return False


def execute(root, result):
    if root.resolve() != CANONICAL or not Path('/.dockerenv').is_file() or os.environ.get('C128_CANONICAL_CONTAINER') != '1':
        raise RuntimeError('Execute only in the supplied canonical Docker container')
    # Standard-library preflight precedes package imports, GPU probes and model init.
    capacity_spec = importlib.util.spec_from_file_location('c128_host_capacity', Path(__file__).with_name('check_capacity.py'))
    capacity_module = importlib.util.module_from_spec(capacity_spec)
    capacity_spec.loader.exec_module(capacity_module)
    capacity = capacity_module.check(result['command'], disk_path=root / 'results')
    archive_audit = verify_archive(root)
    subprocess.run([sys.executable, '-I', str(root / 'container/restore_dependencies.py'), '--check'], check=True)
    if not model_readonly():
        raise RuntimeError('Mount the model directory read-only at its canonical path')
    combination = read_json(root / 'results/service-runs' / SERVICE / 'combination.json')
    for relative, expected in combination['runtime_identity']['model_metadata_sha256'].items():
        if digest(MODEL / relative) != expected:
            raise RuntimeError('Model metadata differs: ' + relative)
    # Docker must expose exactly the selected four physical GPUs. Do not rely on
    # a CUDA mask while a container can still access an eight-GPU host.
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                                      '--format=csv,noheader,nounits'], text=True,
                                     env=result['environment'])
    rows = [[value.strip() for value in line.split(',')] for line in output.splitlines() if line.strip()]
    if len(rows) != 4:
        raise RuntimeError('Docker must expose exactly four GPUs; CUDA selects its logical0..3')
    if any(int(row[1]) > 0 for row in rows):
        raise RuntimeError('Selected GPU memory is already occupied')
    versions = {name: importlib.metadata.version(name) for name in EXPECTED}
    if versions != EXPECTED:
        raise RuntimeError('Installed versions differ: ' + json.dumps(versions))
    with socket.socket() as probe:
        probe.bind(('0.0.0.0', result['port']))
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    run = root / 'results/published-runs' / stamp
    run.mkdir(parents=True, exist_ok=False)
    result['environment']['TASK3_PHASE_RUN_DIR'] = str(run / 'phase-coordinator')
    (run / 'phase-coordinator').mkdir()
    (root / 'runtime/cache/fulltile-gate').mkdir(parents=True, exist_ok=True)
    (root / 'results/profiles').mkdir(parents=True, exist_ok=True)
    result.update({'execute': True, 'gpu_probed': True, 'runtime_versions': versions,
                   'run_directory': str(run), 'source_archive_audit': archive_audit,
                   'host_capacity_preflight': capacity})
    # Record only explicit tuning environment, never arbitrary inherited keys.
    public = dict(result)
    public['environment'] = {k: v for k, v in result['environment'].items()
                             if k.startswith(('TASK3_', 'CUDA_', 'VLLM_', 'NCCL_', 'FLASHINFER_'))
                             or k in ('PATH', 'PYTHONPATH', 'CPATH', 'LD_LIBRARY_PATH', 'PYTHONNOUSERSITE')}
    (run / 'launch.json').write_text(json.dumps(public, indent=2) + '\n')
    (run / 'command.json').write_text(json.dumps(result['command']) + '\n')
    (run / 'source-manifest.sha256').write_text(digest(root / 'SOURCE-MANIFEST.json') + '\n')
    print(json.dumps({'run': str(run), 'service_log': str(run / 'service.log')}) , flush=True)
    with (run / 'service.log').open('xb') as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    os.execve('/bin/bash', ['bash', str(WRAPPER), *result['command'][1:]], result['environment'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--port', type=int, default=8001)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    result = plan(args.root, args.port)
    if args.execute:
        execute(args.root, result)
    else:
        result['environment'] = {k: v for k, v in result['environment'].items()
                                 if k.startswith(('TASK3_', 'CUDA_', 'VLLM_', 'NCCL_'))
                                 or k in ('PATH', 'PYTHONPATH', 'CPATH')}
        result.update({'execute': False, 'service_started': False, 'gpu_probed': False})
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
