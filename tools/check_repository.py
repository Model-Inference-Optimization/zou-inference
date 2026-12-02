#!/usr/bin/env python3
"""Verify the published checkout and saved results, CPU only."""
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ('1-单流推理', '2-高并发推理', '3-Synthetic吞吐优化', '4-Prose文本推理', '5-AgentX长上下文推理')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def verify_manifest(root, rows):
    seen = set()
    require(isinstance(rows, list) and bool(rows), f'Empty manifest: {root}')
    for item in rows:
        relative = item['path']
        parts = PurePosixPath(relative)
        require(relative and not parts.is_absolute() and '..' not in parts.parts,
                f'Unsafe manifest path: {relative}')
        require(relative not in seen, f'Duplicate manifest path: {relative}')
        seen.add(relative)
        path = root / relative
        require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink()
                and path.is_file(), f'Missing or unsafe file: {path}')
        require(path.stat().st_size == item['bytes'] and digest(path) == item['sha256'],
                f'File content differs: {path}')
    return seen


def main():
    require(sys.version_info >= (3, 12), 'Use Python 3.12 or newer for archived-source syntax checks')
    release = json.loads((ROOT / 'RELEASE-MANIFEST.json').read_text())
    files = verify_manifest(ROOT, release['files'])
    git_coverage = 'not available in source ZIP'
    if (ROOT / '.git').exists():
        result = subprocess.run(['git', '-C', str(ROOT), 'ls-files', '-z'],
                                capture_output=True, check=True)
        tracked = set(result.stdout.decode().strip('\0').split('\0'))
        require(tracked == files | {'RELEASE-MANIFEST.json'},
                'Tracked files and release manifest differ: '
                + str(sorted(tracked ^ (files | {'RELEASE-MANIFEST.json'}))))
        git_coverage = 'all tracked files covered'
    manifests = {}
    for name in PROJECTS:
        manifests[name] = {}
        for manifest in ('SOURCE-MANIFEST.json', 'tools-manifest.json'):
            rows = json.loads((ROOT / name / manifest).read_text())
            manifests[name][manifest] = len(verify_manifest(ROOT / name, rows))
    python_files = shell_files = 0
    for relative in sorted(files):
        path = ROOT / relative
        if path.suffix == '.py':
            ast.parse(path.read_bytes(), filename=relative)
            python_files += 1
        elif path.suffix == '.sh':
            result = subprocess.run(['bash', '-n', str(path)], capture_output=True, text=True)
            require(result.returncode == 0, f'Shell syntax failed: {relative}\n{result.stderr}')
            shell_files += 1
    checks = [
        ['tools/check_progress.py'],
        ['1-单流推理/tools/verify_archive.py', '--bundle-root', '1-单流推理'],
        ['2-高并发推理/container/verify_archive.py', '--root', '2-高并发推理'],
        ['2-高并发推理/container/verify_cpu.py'],
        ['2-高并发推理/container/verify_capacity.py'],
        ['3-Synthetic吞吐优化/container/verify_capacity.py'],
        ['3-Synthetic吞吐优化/container/test_audit_result.py'],
        ['3-Synthetic吞吐优化/container/launch.py', '--root', '3-Synthetic吞吐优化/source/work'],
        ['3-Synthetic吞吐优化/container/bench_remote.py', '--model-url', 'http://127.0.0.1:18011/v1'],
        ['5-AgentX长上下文推理/container/verify_tmpfs.py', '--root', '5-AgentX长上下文推理'],
        ['5-AgentX长上下文推理/container/test_tmpfs.py'],
        ['5-AgentX长上下文推理/work/agentx-c64-gpu0123-20261130/tmpfs384-v1/test_cpu.py'],
        ['5-AgentX长上下文推理/container/launch_tmpfs.py', '--root', '5-AgentX长上下文推理'],
        ['5-AgentX长上下文推理/container/verify_peak.py', '--root', '5-AgentX长上下文推理'],
        ['5-AgentX长上下文推理/container/test_peak.py'],
        ['5-AgentX长上下文推理/tools/check_20261202.py'],
        ['5-AgentX长上下文推理/container/verify_latest_cpu.py'],
        ['5-AgentX长上下文推理/container/verify_cpu.py'],
        ['5-AgentX长上下文推理/container/launch_peak.py', '--root', '5-AgentX长上下文推理'],
        ['5-AgentX长上下文推理/container/bench_remote.py', '--model-url', 'http://127.0.0.1:8001/v1', '--levels', 'c64'],
        ['4-Prose文本推理/tools/test_public_tools.py'],
        ['4-Prose文本推理/tools/verify_best.py'],
        ['4-Prose文本推理/tools/test_best_entry.py'],
        ['4-Prose文本推理/tools/bench_remote.py', '--model-url', 'http://127.0.0.1:18007/v1'],
    ]
    # No credentials are passed to any dry-run or CPU fixture.
    env = {key: value for key, value in os.environ.items()
           if key in {'PATH', 'HOME', 'LANG', 'LC_ALL', 'SYSTEMROOT', 'TMPDIR'}}
    completed = []
    # Keep isolated startup while allowing each CLI's explicit sibling modules,
    # exactly as when a user runs `python path/to/tool.py`.
    bootstrap = ('import pathlib,runpy,sys; sys.argv=sys.argv[1:]; '
                 'sys.path.insert(0,str(pathlib.Path(sys.argv[0]).resolve().parent)); '
                 'runpy.run_path(sys.argv[0],run_name="__main__")')
    for args in checks:
        result = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', bootstrap, *args], cwd=ROOT,
                                env=env, capture_output=True, text=True, timeout=120)
        require(result.returncode == 0,
                f'CPU check failed: {args}\n{result.stdout[-8000:]}\n{result.stderr[-8000:]}')
        completed.append(args[0])
        print(f'PASS {args[0]}', file=sys.stderr, flush=True)
    project6 = ROOT / '6-DeepInfer八卡推理优化'
    best = json.loads((project6 / 'results/c64-nccl8192-quiet-20261202/synthetic-v1/result.json').read_text())
    baseline = json.loads((project6 / 'results/c64-best-repeat-20261201/synthetic-v1/result.json').read_text())
    require(best['valid'] and baseline['valid'], 'Project 6 C64 results invalid')
    require(best['points'][0]['agg']['output_tps'] > baseline['points'][0]['agg']['output_tps'],
            'Project 6 C64 best no longer exceeds its baseline')
    require(best['points'][0]['agg']['error_rate'] == 0, 'Project 6 C64 errors present')
    print(json.dumps({'passed': True, 'published_files_verified': len(files),
                      'git_coverage': git_coverage, 'project_manifests': manifests,
                      'python_syntax_files': python_files, 'shell_syntax_files': shell_files,
                      'CPU_checks_passed': len(completed), 'network_used': False,
                      'GPU_probed': False, 'services_started': False,
                      'container_build_verified': False, 'fresh_GPU_reproduction_verified': False},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError, KeyError) as error:
        raise SystemExit(str(error))
