#!/usr/bin/env python3
"""Launch the archived 958.79 tok/s Prose candidate; default is an inert plan.

This entry prepares a new run-local overlay, never patches the selected runtime,
never kills another job, and never submits a benchmark. Model quality and speed
must be independently verified after deployment.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

ARCHIVE = Path('archive/task7/work/prose-c64-20261202')
HISTORICAL_SITE = '/home/zoujiarui/aiinfra/task7/runtime/vllm-0.34.0-managed/lib/python3.12/site-packages'
SOURCE_SHA = {'tp4-ep/sitecustomize.py': 'ed2d3f00056804e13bb1998cf3a0730131d64b220f3227d068ba4773ef8f4642', 'tp4-ep/tp4_ep_adapter.py': 'e01fc7ce50c7a7f37892fedd4af9f3210e395becd4c69bfd6fd76341ba80b8ad', 'tp4-ep/tp4_ep_bootstrap.py': 'ca50f0a30e2ece67a91244d1572a3f26d50ec14cb3e9eff6e80b02ee6af66b91', 'tp4-ep/tp4_ep_warmup.py': '33551b03d8b86c149e5662372e4ee6957acba021e86713a9c0379fdc9a689545', 'tuning/prose_tuning_scheduler.py': 'c1238e6f6ffeeebc7ff88f06de251f5d94748777b1cf9a8c92f821192062961c', 'tuning/tuning_control.py': '2be526916e8db6c3efe4292a40d56d77357929e2a4f37e5f89739e7965ddbddf', 'int8-g8/fp8_bootstrap.py': 'df621e2f6a157f040c0583d886893927ae542a8ee5034bf97853de42d0bdaa24', 'int8-g8/int8_transport.py': 'b41125f9f13bf7ab737c4aaa9e96c93d4c9dc93d08c92de39ceb41ac285cdd6e', 'int8-g8/probe.py': 'a4a832b2d67fa46cb1ef6c3a88c540a3a3f04f11d69ff138b282086f56b7aefd', 'int8-g8/probe_gather.py': '99df1a53df8fa1c5bc25fb693b246545acc073e5fe9bc06c6ff9f0282960a608', 'int8-g8/probe_int8.py': '77957a8bb055cfc54451aaad0f89813c9c8c5f51daa538bfb994c526715a3a07', 'int8-g8/sitecustomize.py': '954ccffa04805338cfb03506601edaf8b13b7f6c95715a5e69092dc8780ea5e0', 'int8-g8/source-manifest.json': 'a1250361ef9db8c6c971f712ad0d5f1ab1cf32cd2c35dd2594084045f7d58945', 'int8-g8/source_pins.json': '90298632d3aef3b60d5908ba3f17a092bce6636cb7508df8d0ba8024832b757f', 'int8-g8/sum_op.py': '65843e90c6bd91c57bdb6c3dc7778f92cb7a031477847b52845320a78ea5693e', 'int8-g8/transport.py': 'ab929577c0429b3caef8bcea1a289e4b54183f8cc08245fcd092e027af624c76', 'admin/prose_admin.py': 'e8b565efd5fc1728cdb233363aa6d6f2bb187ec5437db22b4ecde5760416f3fc'}
CONTROL = {'interval': 1, 'token_budget': 4096, 'long_prefill_threshold': 0, 'cache_window': 0}
ALLOWED_ENV = ('HOME', 'USER', 'LOGNAME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH',
               'CUDA_PATH', 'CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH', 'CC', 'CXX')
FORBIDDEN_RUNTIME = (Path('/home/zoujiarui/aiinfra/.venv'),
                     Path('/home/zoujiarui/aiinfra/task3/runtime/venvs'),
                     Path('/home/zoujiarui/aiinfra/task7/runtime'))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def absolute(value, name):
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(name + ' must be an absolute path')
    if any(part == '..' for part in path.parts):
        raise ValueError(name + ' must not contain parent traversal')
    return path


def reject_symlinks(path):
    for item in (path, *path.parents):
        if item.is_symlink():
            raise ValueError('Symlink path rejected: ' + str(item))


def reject_shared(path):
    for candidate in (path, path.resolve()):
        if any(candidate == old or old in candidate.parents
               for entry in FORBIDDEN_RUNTIME for old in (entry, entry.resolve())):
            raise ValueError('Use a dedicated runtime, not a historical shared environment')


def checked_source(root):
    root = absolute(str(root), 'project root')
    reject_symlinks(root)
    source = root / ARCHIVE
    output = {}
    for relative, expected in SOURCE_SHA.items():
        path = source / relative
        reject_symlinks(path)
        if not path.is_file() or source.resolve() not in path.resolve().parents:
            raise ValueError('Missing or escaped archived source: ' + relative)
        data = path.read_bytes()
        if digest(data) != expected:
            raise ValueError('Archived source SHA256 differs: ' + relative)
        output[relative] = data
    module = ast.parse(output['tp4-ep/tp4_ep_bootstrap.py'])
    assignments = [node for node in module.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == 'PINS' for target in node.targets)]
    if len(assignments) != 1:
        raise ValueError('Expected one native source pin table')
    pins = ast.literal_eval(assignments[0].value)
    if len(pins) != 13 or any(not isinstance(k, str) or not re.fullmatch('[0-9a-f]{64}', v)
                              or Path(k).is_absolute() or '..' in Path(k).parts
                              for k, v in pins.items()):
        raise ValueError('Expected all thirteen exact native source pins')
    extra = json.loads(output['int8-g8/source_pins.json'])
    for relative, expected in extra.items():
        if Path(relative).is_absolute() or '..' in Path(relative).parts or not re.fullmatch('[0-9a-f]{64}', expected):
            raise ValueError('Invalid INT8 source pin')
        name = 'vllm/' + relative
        if name in pins and pins[name] != expected:
            raise ValueError('Conflicting INT8 native source pin')
        pins[name] = expected
    if len(extra) != 4 or len(pins) != 16:
        raise ValueError('Expected sixteen combined native source pins')
    return output, pins


def build_plan(root, environ, now=None):
    """Pure stdlib/filesystem inspection; no subprocess, GPU or credential read."""
    sources, pins = checked_source(root)
    python = absolute(environ.get('PROSE_PYTHON', ''), 'PROSE_PYTHON')
    model = absolute(environ.get('MODEL_DIR', ''), 'MODEL_DIR')
    reject_shared(python)
    gpu = environ.get('GPU_IDS', '')
    if not re.fullmatch(r'(?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*)){3}', gpu):
        raise ValueError('GPU_IDS must be exactly four nonnegative numeric IDs')
    if len(set(gpu.split(','))) != 4:
        raise ValueError('GPU_IDS contains duplicate IDs')
    port_text = environ.get('PORT', '18007')
    if not re.fullmatch('[0-9]{1,5}', port_text) or not 1024 <= int(port_text) <= 65535:
        raise ValueError('PORT must be in 1024..65535')
    port = int(port_text)
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime(now))
    run = absolute(environ.get('PROSE_RUN_DIR', str(root / 'results' / f'prose-best-{stamp}-{os.getpid()}')), 'PROSE_RUN_DIR')
    reject_symlinks(run)
    if run.exists():
        raise ValueError('PROSE_RUN_DIR already exists; choose a new directory')
    if run == root or run in root.parents or root / 'archive' == run or root / 'archive' in run.parents or root / 'tools' == run or root / 'tools' in run.parents:
        raise ValueError('Run directory must not overwrite project sources')
    cuda = environ.get('CUDA_HOME', '/usr/local/cuda')
    absolute(cuda, 'CUDA_HOME')
    clean = {name: environ[name] for name in ALLOWED_ENV if environ.get(name)}
    clean.update({
        'PATH': f'{python.parent}:{cuda}/bin:/usr/local/bin:/usr/bin:/bin',
        'CUDA_HOME': cuda, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': gpu,
        'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONPATH': os.pathsep.join(str(run / 'overlay' / name) for name in ('int8-g8', 'admin', 'tp4-ep', 'tuning')),
        'PROSE_FP8_TP_SUM': '1', 'PROSE_FP8_SUM_SITE': 'both',
        'PROSE_FP8_SUM_MIN_ROWS': '1024',
        'PROSE_ENABLE_B12X_TP4_EP': '1', 'PROSE_SCHED_CONTROL': str(run / 'control.json'),
        'VLLM_USE_BREAKABLE_CUDAGRAPH': '1', 'NCCL_PROTO': 'AllReduce:Simple',
        'NCCL_MIN_NCHANNELS': '16', 'NCCL_MAX_NCHANNELS': '16',
        'TMPDIR': str(run / 'tmp'), 'XDG_CACHE_HOME': str(run / 'cache/xdg'),
        'CUDA_CACHE_PATH': str(run / 'cache/cuda'), 'TRITON_CACHE_DIR': str(run / 'cache/triton'),
        'TORCH_EXTENSIONS_DIR': str(run / 'cache/torch-extensions'),
        'B12X_COMPILE_CACHE_DIR': str(run / 'cache/b12x'),
        'FLASHINFER_WORKSPACE_BASE': str(run / 'cache/flashinfer'),
        'VLLM_CACHE_ROOT': str(run / 'cache/vllm'),
    })
    compilation = {'mode': 0, 'cudagraph_mode': 'FULL_AND_PIECEWISE',
                   'max_prefill_cudagraph_capture_tokens': 8192}
    profiler = {'profiler': 'torch', 'torch_profiler_dir': str(run / 'profiles'),
                'ignore_frontend': True, 'torch_profiler_use_gzip': True,
                'torch_profiler_with_stack': False, 'capture_torch_profiler': False,
                'max_iterations': 8}
    command = [str(python), str(python.parent / 'vllm'), 'serve', str(model),
               '--tensor-parallel-size', '4', '--host', '127.0.0.1', '--port', str(port),
               '--served-model-name', 'deepseek-v4-flash', '--moe-backend', 'b12x',
               '--speculative-config', json.dumps({'method': 'dspark', 'num_speculative_tokens': 2}, separators=(',', ':')),
               '--enable-batch-sharded-sampling', '--enable-force-include-usage',
               '--enable-prompt-tokens-details', '--max-num-batched-tokens', '8192',
               '--scheduler-cls', 'prose_tuning_scheduler.TunableDecodeFirstScheduler',
               '--compilation-config', json.dumps(compilation, separators=(',', ':')),
               '--prefix-cache-retention-interval', '4096', '--enable-expert-parallel',
               '--all2all-backend', 'allgather_reducescatter',
               '--middleware', 'prose_admin.CacheReset',
               '--profiler-config', json.dumps(profiler, separators=(',', ':'))]
    return {'root': str(root), 'run': str(run), 'command': command, 'environment': clean,
            'control': CONTROL, 'archived_source_sha256': dict(SOURCE_SHA),
            'native_source_pins': pins, 'gpu_initialized': False,
            'readiness_or_performance_verified': False}, sources


def adapt_bootstrap(original, purelib):
    needle = ('RUNTIME = Path("' + HISTORICAL_SITE + '")').encode()
    if original.count(needle) != 1:
        raise ValueError('Cannot locate exactly one historical runtime declaration')
    return original.replace(needle, ('RUNTIME = Path(' + repr(str(purelib)) + ')').encode(), 1)


def adapt_int8_bootstrap(original, purelib):
    needle = ('RUNTIME = Path(' + repr(HISTORICAL_SITE + '/vllm') + ')').encode()
    if original.count(needle) != 1:
        raise ValueError('Cannot locate the measured INT8 runtime declaration')
    return original.replace(needle, ('RUNTIME = Path(' + repr(str(purelib / 'vllm')) + ')').encode(), 1)

def verify_native(purelib, pins):
    for relative, expected in pins.items():
        path = purelib / relative
        reject_symlinks(path)
        if purelib.resolve() not in path.resolve().parents or not path.is_file() or digest(path.read_bytes()) != expected:
            raise ValueError('Native source SHA256 differs: ' + relative)


def check_gpus(gpu_ids, env):
    rows = subprocess.check_output(['nvidia-smi', '-i', gpu_ids, '--query-gpu=memory.used',
                                    '--format=csv,noheader,nounits'], env=env, text=True).splitlines()
    if len(rows) != 4 or any(not re.fullmatch(r'\s*[0-9]+\s*', line) or int(line) > 32 for line in rows):
        raise ValueError('Selected GPUs occupied; no process was stopped')
    apps = subprocess.check_output(['nvidia-smi', '-i', gpu_ids, '--query-compute-apps=pid',
                                    '--format=csv,noheader,nounits'], env=env, text=True)
    if apps.strip():
        raise ValueError('Selected GPUs have compute processes; no process was stopped')


def check_port(port):
    with socket.socket() as sock:
        try:
            sock.bind(('127.0.0.1', port))
        except OSError as error:
            raise ValueError('Port occupied; no service was stopped') from error


def execute(plan, sources, environ):
    """Explicit execution only. No model credentials are read before os.execve."""
    root, run = Path(plan['root']), Path(plan['run'])
    command, runtime_env = plan['command'], dict(plan['environment'])
    # The inspection Python is isolated; do not activate the pending sitecustomize.
    inspection_env = {key: value for key, value in runtime_env.items()
                      if key not in ('PYTHONPATH', 'PROSE_ENABLE_B12X_TP4_EP', 'PROSE_SCHED_CONTROL')
                      and key not in ('TMPDIR', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'TRITON_CACHE_DIR',
                                      'TORCH_EXTENSIONS_DIR', 'B12X_COMPILE_CACHE_DIR',
                                      'FLASHINFER_WORKSPACE_BASE', 'VLLM_CACHE_ROOT')}
    runtime_check = subprocess.check_output([command[0], '-I', str(root / 'tools/prepare_runtime.py'),
                                            '--root', str(root)], env=inspection_env, text=True)
    # Python <=3.13 with -S does not initialize venv prefix. Supply the selected
    # executable's lexical venv prefix explicitly to stdlib sysconfig.
    code = ('import json,sysconfig; from pathlib import Path; '
            'p=Path(__import__("sys").argv[1]); '
            'print(json.dumps({"purelib":sysconfig.get_path("purelib",vars={"base":str(p),"platbase":str(p)})}))')
    info = json.loads(subprocess.check_output([command[0], '-I', '-S', '-c', code,
                                              str(Path(command[0]).parent.parent)], env=inspection_env, text=True))
    purelib = absolute(info['purelib'], 'runtime purelib')
    reject_shared(purelib)
    reject_symlinks(purelib)
    if Path(command[0]).parent.parent.resolve() not in purelib.resolve().parents:
        raise ValueError('site-packages escapes the selected dedicated environment')
    verify_native(purelib, plan['native_source_pins'])
    check_gpus(runtime_env['CUDA_VISIBLE_DEVICES'], inspection_env)
    check_port(int(command[command.index('--port') + 1]))
    reject_symlinks(run)
    if run.exists():
        raise ValueError('Run directory appeared during validation; nothing overwritten')
    run.parent.mkdir(parents=True, exist_ok=True)
    run.mkdir(exist_ok=False)
    for directory in ('overlay/tp4-ep', 'overlay/tuning', 'overlay/int8-g8', 'overlay/admin', 'profiles', 'tmp', 'cache/xdg', 'cache/cuda',
                      'cache/triton', 'cache/torch-extensions', 'cache/b12x', 'cache/flashinfer', 'cache/vllm'):
        (run / directory).mkdir(parents=True, exist_ok=True)
    transformations = []
    for relative, original in sources.items():
        data = adapt_bootstrap(original, purelib) if relative == 'tp4-ep/tp4_ep_bootstrap.py' else original
        if relative == 'int8-g8/fp8_bootstrap.py':
            data = adapt_int8_bootstrap(original, purelib)
        (run / 'overlay' / relative).write_bytes(data)
        transformations.append({'path': relative, 'source_sha256': digest(original),
                                'run_sha256': digest(data), 'runtime_path_only_relocated': data != original})
    (run / 'control.json').write_text(json.dumps(CONTROL, indent=2) + '\n')
    (run / 'runtime-check.txt').write_text(runtime_check)
    receipt = {**plan, 'runtime_site_packages': str(purelib), 'overlay_transformations': transformations}
    (run / 'launch.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    # Deliberately read the model credential only after non-secret receipts exist.
    key = environ.get('MODEL_API_KEY')
    if key:
        runtime_env['VLLM_API_KEY'] = key
    os.chdir(root)
    os.execve(command[0], command, runtime_env)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    root = absolute(str(args.root), 'project root')
    plan, sources = build_plan(root, os.environ)
    if not args.execute:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    execute(plan, sources, os.environ)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.SubprocessError, KeyError) as error:
        raise SystemExit('Prose launch refused: ' + str(error))
