#!/usr/bin/env python3
"""Docker build only: install the exact saved wheel/lock into the canonical venv."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path('/home/zoujiarui/aiinfra/task3')
VERSION = 'vllm-nightly-be47189f3'
SHA = 'd0750e03054efef10f10d9e0d5ac1d730b085011587bec2947a5d9507d892c80'
URL = ('https://wheels.vllm.ai/be47189f37f6162991366ff6b91539f6e9d1f432/'
       'vllm-0.34.0rc1.dev302%2Bgbe47189f3-cp38-abi3-manylinux_2_28_x86_64.whl')
WHEEL = 'vllm-0.34.0rc1.dev302+gbe47189f3-cp38-abi3-manylinux_2_28_x86_64.whl'


def main():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError('Python3.12 required')
    metadata = json.loads((ROOT / 'runtime/venvs' / (VERSION + '-wheel-metadata.json')).read_text())
    if metadata['wheel_sha256'] != SHA or metadata['url'] != URL:
        raise RuntimeError('Pinned official wheel metadata changed')
    venv = ROOT / 'runtime/venvs' / VERSION
    subprocess.run([sys.executable, '-I', '-m', 'venv', str(venv)], check=True)
    python = str(venv / 'bin/python')
    with tempfile.TemporaryDirectory(prefix='c128-wheel-') as temp:
        wheel = Path(temp) / WHEEL
        digest = hashlib.sha256()
        with urllib.request.urlopen(URL, timeout=120) as source, wheel.open('wb') as target:
            for chunk in iter(lambda: source.read(8 * 1024**2), b''):
                digest.update(chunk)
                target.write(chunk)
        if digest.hexdigest() != SHA:
            raise RuntimeError('Official wheel SHA mismatch')
        original = (ROOT / 'runtime/venvs' / (VERSION + '-requirements.lock.txt')).read_text()
        lines = original.splitlines()
        candidates = [i for i, line in enumerate(lines) if line.startswith('vllm @ file:')]
        if len(candidates) != 1:
            raise RuntimeError('Expected one saved local vLLM wheel URL')
        lines[candidates[0]] = 'vllm @ ' + wheel.as_uri()
        requirement = Path(temp) / 'requirements.txt'
        requirement.write_text('\n'.join(lines) + '\n')
        subprocess.run([python, '-I', '-m', 'pip', 'install', '--disable-pip-version-check',
                        '--index-url', 'https://pypi.org/simple', '-r', str(requirement)], check=True)
        subprocess.run([python, '-I', '-m', 'pip', 'check'], check=True)
    # Recreate exact saved native source bytes inside this new image only.
    subprocess.run([python, '-I', str(ROOT / 'container/restore_dependencies.py')], check=True)
    # Source snapshots/lockfiles are never rewritten by installation.
    print('Installed pinned runtime; GPU initialization and portability remain untested.')


if __name__ == '__main__':
    main()
