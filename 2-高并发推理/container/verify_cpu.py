#!/usr/bin/env python3
"""Local CPU fixtures for publication tools; no Docker, SSH, torch or GPU calls."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('c128_launch_fixture', ROOT / 'launch.py')
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)
passed = []


def fails(fn, text):
    try:
        fn()
    except (ValueError, RuntimeError) as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError('Expected failure: ' + text)


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    for index, relative in enumerate(launch.ENV_SOURCES):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('export TASK3_TEST=literal\nexport TASK3_LITERAL_JSON=\'{"a":4}\'\n' if index == 0 else '')
    base = root / 'results/service-runs' / launch.SERVICE
    base.mkdir(parents=True)
    command = [str(launch.WRAPPER), 'serve', str(launch.MODEL), '--host', '127.0.0.1', '--port', '8001',
               '--worker-extension-cls', 'balanced_k4_packet_20261115.extension.BalancedK4PacketWorkerExtension',
               '--speculative-config', '{"method":"dspark","num_speculative_tokens":4}']
    import shlex
    (base / 'command.txt').write_text(shlex.join(command))
    combination = {'overlay_flags': {'TASK3_TEST': 'literal', 'TASK3_DISABLED': '0'},
                   'additional_settings': {'worker_extension_cls': command[8],
                    'nccl_controls': {'NCCL_PROTO':'Simple','NCCL_MIN_NCHANNELS':'16','NCCL_MAX_NCHANNELS':'16'}}}
    # Locate extension from actual argv position rather than relying on this fixture indexing.
    combination['additional_settings']['worker_extension_cls'] = command[command.index('--worker-extension-cls') + 1]
    (base / 'combination.json').write_text(json.dumps(combination))
    os.environ['TASK3_INHERITED_POISON'] = 'should-not-propagate'
    os.environ['PYTHONPATH'] = '/inherited-poison'
    os.environ['OPENAI_API_KEY'] = 'fixture-no-real-key'
    result = launch.plan(root, 8123)
    assert result['environment']['CUDA_VISIBLE_DEVICES'] == '0,1,2,3'
    assert 'TASK3_INHERITED_POISON' not in result['environment']
    assert 'OPENAI_API_KEY' not in result['environment']
    assert result['environment']['PYTHONPATH'].startswith(str(launch.CANONICAL))
    assert result['command'][result['command'].index('--host') + 1] == '0.0.0.0'
    assert result['command'][result['command'].index('--port') + 1] == '8123'
    assert result['environment']['TASK3_DISABLED'] == '0'
    assert json.loads(result['environment']['TASK3_LITERAL_JSON']) == {'a':4}
    assert result['gpu_probed'] is False
    passed.append('dryrun-fixed-four-canonical-mapping-literal-json-environment-whitelist')
    fails(lambda: launch.execute(root, result), 'supplied canonical Docker')
    passed.append('execute-refuses-outside-canonical-container-before-gpu')
    fails(lambda: launch.plan(root, 80), 'nonprivileged')
    passed.append('nonprivileged-port-validation')
    combination['overlay_flags']['TASK3_TEST'] = 'different'
    (base / 'combination.json').write_text(json.dumps(combination))
    fails(lambda: launch.plan(root), 'disagree')
    passed.append('archived-source-env-disagreement-rejected')
    combination['overlay_flags']['TASK3_TEST'] = 'literal'
    (base / 'combination.json').write_text(json.dumps(combination))
    (root / launch.ENV_SOURCES[0]).write_text('export TASK3_EVIL=$(touch /tmp/should-not-run)\n')
    fails(lambda: launch.plan(root), 'Unsupported environment assignment')
    passed.append('shell-substitution-rejected-never-executed')
    fails(lambda: launch._audit.inside(root, '../escape'), 'Unsafe')
    fails(lambda: launch._audit.inside(root, '/absolute'), 'Unsafe')
    passed.append('archive-path-traversal-rejected')
assert not {'torch','vllm','triton'} & sys.modules.keys()
print(json.dumps({'passed':len(passed),'groups':passed,'gpu_probed':False,
                  'docker_executed':False,'imports_torch_vllm_triton':False},indent=2))
