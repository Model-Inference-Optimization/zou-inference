"""CPU-only contracts for a four-rank, standalone PCIe BF16 RS gate."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import ast
import hashlib
import json
import math
import struct

ROOT = Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
SITE = Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages')
ROWS = (32, 48, 64, 80, 96, 112, 128, 160)
HIDDEN = 4096
WORLD = 4
PATTERNS = ('random', 'zero', 'cancellation', 'signed_extreme', 'skew')
SOURCE_RELATIVE = (
    'flashinfer/comm/pcie_ipc_collectives/reduce_scatter.py',
    'flashinfer/comm/pcie_ipc_collectives/reduce_scatter_policy.py',
    'flashinfer/comm/pcie_ipc_collectives/_ag_rs_workspace.py',
    'flashinfer/comm/pcie_ipc_collectives/_ag_rs_tuning.py',
    'flashinfer/comm/pcie_ipc_collectives/_ag_rs_module.py',
    'flashinfer/comm/pcie_ipc_collectives/_lifecycle.py',
    'flashinfer/comm/pcie_ipc_collectives/_constants.py',
    'flashinfer/comm/cuda_ipc.py',
    'flashinfer/data/csrc/pcie_ipc_reduce_scatter.cu',
    'flashinfer/data/include/flashinfer/comm/pcie_ipc_reduce_scatter.cuh',
    'flashinfer/data/include/flashinfer/comm/pcie_ipc_common.cuh',
    'vllm/distributed/device_communicators/pynccl.py',
    'vllm/distributed/device_communicators/pynccl_wrapper.py',
)


def validated_request(output_dir, visible, world, local_rank, rows, hidden, warmup, repeat, samples):
    out = Path(output_dir)
    if not out.is_absolute() or not out.is_relative_to(ROOT / 'results'):
        raise ValueError('output must be an absolute new directory under isolated results')
    if out == ROOT / 'results' or '..' in out.parts:
        raise ValueError('explicit result subdirectory required')
    if visible.replace(' ', '') != '0,1,2,3' or world != WORLD or local_rank not in range(WORLD):
        raise ValueError('only exactly four physical GPUs 0,1,2,3 in that order are authorized')
    if tuple(rows) != ROWS or hidden != HIDDEN:
        raise ValueError('fixed standalone RS shape contract')
    if warmup < 0 or repeat <= 0 or samples < 3:
        raise ValueError('nonnegative warmup, positive repeats, at least three samples required')
    return out


def source_manifest():
    return {str(SITE / n): hashlib.sha256((SITE / n).read_bytes()).hexdigest() for n in SOURCE_RELATIVE}


def verify_manifest(path):
    expected = json.loads(Path(path).read_text())['sources']
    actual = source_manifest()
    if actual != expected:
        raise RuntimeError('source drift; do not run a gate against unreviewed dependency bytes')
    return actual


def cpu_policy():
    """Execute actual policy AST without importing torch or FlashInfer."""
    name = SITE / 'flashinfer/comm/pcie_ipc_collectives/reduce_scatter_policy.py'
    tree = ast.parse(name.read_text(), filename=str(name))
    keep = []
    for n in tree.body:
        if isinstance(n, ast.ImportFrom):
            if n.module in ('dataclasses', 'enum', 'functools', 'typing'):
                keep.append(n)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            if isinstance(n, ast.FunctionDef):
                n.decorator_list = [d for d in n.decorator_list if not (isinstance(d, ast.Name) and d.id == 'flashinfer_api')]
            keep.append(n)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            keep.append(n)
    module = ast.Module(body=keep, type_ignores=[])
    namespace = {'__name__': '_pcie_rs_cpu_policy', 'AG_RS_MAX_BLOCKS': 64, 'AG_RS_MAX_THREADS': 512, 'PACK_BYTES': 16}
    import sys, types
    fixture = types.ModuleType(namespace['__name__'])
    fixture.__dict__.update(namespace)
    sys.modules[fixture.__name__] = fixture
    exec(compile(ast.fix_missing_locations(module), str(name) + '<cpu-policy>', 'exec'), fixture.__dict__)
    return fixture


def tactic_tuple(config):
    return (int(config.variant), int(config.blocks), int(config.threads))


def sensible_fixed_configs(policy, rows):
    """Both four-rank algorithms; all admitted 4..64-block, 128..512-thread choices."""
    configs = []
    seed = policy.get_pcie_ipc_reduce_scatter_launch_config(WORLD, rows * HIDDEN)
    if seed is None:
        raise RuntimeError('shape unexpectedly unsupported')
    configs.append(seed)
    packs = rows * HIDDEN * 2 // 16
    for variant, blocks, threads in product(
        (policy.PcieIpcReduceScatterVariant.FLAT_CYCLIC, policy.PcieIpcReduceScatterVariant.FLAT_ONE_PACK),
        (4, 8, 16, 32, 64), (128, 256, 512),
    ):
        cfg = policy.PcieIpcReduceScatterLaunchConfig(blocks, threads, variant)
        if blocks <= math.ceil(packs / threads) and policy._is_launchable(WORLD, cfg, 64, False):
            configs.append(cfg)
    return tuple({tactic_tuple(c): c for c in configs}.values())


def scalar_value(pattern, rank, row, col, generation):
    """Exactly representable BF16 patterns, no overflow, deterministic changed inputs."""
    code = (row * 13 + col * 7 + generation * 11) % 31 - 15
    if pattern == 'random':
        bits = ((row * 1103515245 + col * 12345 + (rank + 1) * 2654435761 + generation * 1013904223) & 0x7fffffff)
        return ((bits % 513) - 256) / 64.0
    if pattern == 'zero':
        return 0.0
    if pattern == 'cancellation':
        # Powers of two cancel exactly in FP32; the small residual exposes BF16 intermediate rounding.
        return (1024.0, code / 64.0, -1024.0, code / 32.0)[rank]
    if pattern == 'signed_extreme':
        sign = -1.0 if (row + col + generation) % 2 else 1.0
        return sign * (32768.0, -16384.0, 8192.0, -4096.0)[rank]
    if pattern == 'skew':
        return code / 8.0 if rank == generation % WORLD else 0.0
    raise ValueError('unknown pattern')


def bf16_round(value):
    """IEEE FP32 -> BF16 round-to-nearest-even, for CPU oracle assertions."""
    u = struct.unpack('<I', struct.pack('<f', float(value)))[0]
    u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000
    return struct.unpack('<f', struct.pack('<I', u))[0]


def exact_oracle(pattern, destination_rank, local_row, col, generation, rows):
    row = destination_rank * rows + local_row
    return bf16_round(sum(bf16_round(scalar_value(pattern, r, row, col, generation)) for r in range(WORLD)))
