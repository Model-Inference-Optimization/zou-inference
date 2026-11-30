#!/usr/bin/env python3
"""Install only the archived B12X shim and exact128→512MiB workspace patch.

Default check-only. Use --apply exclusively inside your dedicated vLLM0.34.0
virtual environment. Imports no torch, vLLM or FlashInfer and touches no GPU.
"""
import argparse
import hashlib
import importlib.metadata
from pathlib import Path
import shutil
import sys
import sysconfig

STOCK = '29a01318054fadbe9bf0764fc3c7fe0dcfd202134f9d97dad96202290115a01f'
PATCHED = 'd5721a284bd7ebd9c5478813de32659d95759916dacfecec9594eb9f9e57c5c8'
FORBIDDEN = (Path('/home/zoujiarui/aiinfra/.venv'), Path('/home/zoujiarui/aiinfra/task3/runtime/venvs'), Path('/home/zoujiarui/aiinfra/task7/runtime'))

def reject_shared(path):
    candidate = Path(path).expanduser().absolute()
    for resolved in (candidate, candidate.resolve()):
        if any(resolved == old or old in resolved.parents for entry in FORBIDDEN for old in (entry, entry.resolve())):
            raise SystemExit('Refusing historical shared runtime: ' + str(candidate))
    return candidate



def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--apply', action='store_true')
    args = ap.parse_args()
    reject_shared(sys.prefix)
    if sys.prefix == sys.base_prefix:
        raise SystemExit('Use a dedicated virtual environment, not system/shared Python')
    versions = {name: importlib.metadata.version(name) for name in ['vllm','flashinfer-python','torch','triton']}
    if versions['vllm'] != '0.34.0' or versions['flashinfer-python'] != '0.7.3' or versions['torch'] != '2.14.0+cu130' or versions['triton'] != '3.8.0':
        raise SystemExit('Unexpected versions: ' + repr(versions))
    source = args.root / 'archive/task7/installed-source'
    target = reject_shared(sysconfig.get_paths()['purelib'])
    if Path(sys.prefix).resolve() not in target.resolve().parents:
        raise SystemExit('Target site-packages is outside selected dedicated venv')
    sparse = target / 'vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py'
    if sha(source/'vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py') != PATCHED or sha(sparse) not in [STOCK,PATCHED]:
        raise SystemExit('Workspace source differs; do not guess patch anchors')
    shim = target / 'b12x/__init__.py'
    original = source / 'b12x/__init__.py'
    if shim.exists() and sha(shim) != sha(original):
        raise SystemExit('Another B12X package exists; use a fresh dedicated environment')
    if not (target / 'flashinfer/experimental/b12x/_api.py').is_file():
        raise SystemExit('Expected FlashInfer embedded B12X implementation missing')
    if not args.apply and (sha(sparse) != PATCHED or not shim.exists()):
        raise SystemExit('Run prepare_runtime.py --apply in this dedicated venv first')
    if args.apply:
        if sha(sparse) == STOCK:
            sparse.write_bytes((source/'vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py').read_bytes())
        shim.parent.mkdir(exist_ok=True)
        if not shim.exists():
            shim.write_bytes(original.read_bytes())
    print({'versions':versions,'apply':args.apply,'gpu_initialized':False,
           'workspace_sha256':sha(sparse),'shim_installed':shim.exists()})


if __name__ == '__main__':
    main()
