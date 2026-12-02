"""Validate the gate without importing torch/vLLM/FlashInfer or initializing CUDA."""
from __future__ import annotations
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from contract import HIDDEN, PATTERNS, ROOT, ROWS, WORLD, bf16_round, cpu_policy, exact_oracle, scalar_value, sensible_fixed_configs, tactic_tuple, validated_request, verify_manifest


def main():
    here = Path(__file__).resolve().parent
    for file in here.glob('*.py'):
        compile(file.read_text(), str(file), 'exec')
    manifest = verify_manifest(here / 'source-manifest.json')
    checks = 0
    for rank in range(WORLD):
        for rows in (ROWS,):
            validated_request(str(ROOT / 'results/cpu-dummy-not-created'), '0,1,2,3', WORLD, rank, rows, HIDDEN, 0, 1, 3)
            checks += 1
    mutations = [('/tmp/not-allowed', '0,1,2,3', 4, 0, ROWS, HIDDEN, 0, 1, 3),
                 (str(ROOT / 'results/../bad'), '0,1,2,3', 4, 0, ROWS, HIDDEN, 0, 1, 3),
                 (str(ROOT / 'results/x'), '4,5,6,7', 4, 0, ROWS, HIDDEN, 0, 1, 3),
                 (str(ROOT / 'results/x'), '0,1,2,3,4', 4, 0, ROWS, HIDDEN, 0, 1, 3),
                 (str(ROOT / 'results/x'), '0,1,2,3', 8, 0, ROWS, HIDDEN, 0, 1, 3),
                 (str(ROOT / 'results/x'), '0,1,2,3', 4, 4, ROWS, HIDDEN, 0, 1, 3),
                 (str(ROOT / 'results/x'), '0,1,2,3', 4, 0, (80,), HIDDEN, 0, 1, 3),
                 (str(ROOT / 'results/x'), '0,1,2,3', 4, 0, ROWS, 2048, 0, 1, 3),
                 (str(ROOT / 'results/x'), '0,1,2,3', 4, 0, ROWS, HIDDEN, -1, 1, 3),
                 (str(ROOT / 'results/x'), '0,1,2,3', 4, 0, ROWS, HIDDEN, 0, 0, 3),
                 (str(ROOT / 'results/x'), '0,1,2,3', 4, 0, ROWS, HIDDEN, 0, 1, 2)]
    for args in mutations:
        try:
            validated_request(*args)
        except ValueError:
            checks += 1
        else:
            raise AssertionError('invalid launch contract accepted')
    policy = cpu_policy()
    catalogue = {}
    for rows in ROWS:
        cfgs = sensible_fixed_configs(policy, rows)
        assert cfgs and len(cfgs) == len(set(tactic_tuple(c) for c in cfgs))
        assert {int(c.variant) for c in cfgs} == {0, 1}
        for c in cfgs:
            assert policy._is_launchable(4, c, 64, False)
            assert c.blocks * c.threads <= rows * HIDDEN // 8 + c.threads
            checks += 1
        assert not policy._is_launchable(4, policy.PcieIpcReduceScatterLaunchConfig(8, 256, policy.PcieIpcReduceScatterVariant.TOPOLOGY_CYCLIC), 64)
        catalogue[str(rows)] = [tactic_tuple(c) for c in cfgs]
    values = []
    for pattern in PATTERNS:
        for generation in range(3):
            for destination in range(WORLD):
                for row in (0, 1, 31):
                    for col in (0, 1, 15, HIDDEN - 1):
                        x = exact_oracle(pattern, destination, row, col, generation, 32)
                        assert abs(x) < 3.4e38
                        assert x == bf16_round(x)
                        if pattern == 'zero':
                            assert x == 0
                        if pattern == 'signed_extreme':
                            assert abs(x) == 20480
                        if pattern == 'skew':
                            physical_row = destination * 32 + row
                            assert x == bf16_round(scalar_value(pattern, generation % WORLD, physical_row, col, generation))
                        values.append(x)
                        checks += 1
    # Import the real gate with a blocker: any import of a GPU stack now is a failure.
    class BlockGPU:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split('.')[0] in ('torch', 'vllm', 'flashinfer', 'cuda'):
                raise AssertionError('CPU preparation imported GPU dependency: ' + fullname)
    blocker = BlockGPU()
    sys.meta_path.insert(0, blocker)
    try:
        spec = importlib.util.spec_from_file_location('_pcie_rs_gate_cpu_import', here / 'gate.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        parsed = module.parse_args(['--output-dir', str(ROOT / 'results/x'), '--no-tune'])
        assert not parsed.tune
        assert parsed.samples == 3
        checks += 1
    finally:
        sys.meta_path.remove(blocker)
    assert not any(n.split('.')[0] in ('torch', 'vllm', 'flashinfer', 'cuda') for n in sys.modules)
    tree = ast.parse((here / 'gate.py').read_text())
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    main_calls = [n for n in ast.walk(functions['main']) if isinstance(n, ast.Call)]
    assert any(isinstance(n.func, ast.Attribute) and n.func.attr == 'can_device_access_peer' for n in main_calls)
    assert any(isinstance(n.func, ast.Attribute) and n.func.attr == 'tune' for n in main_calls)
    assert any(isinstance(n.func, ast.Attribute) and n.func.attr == 'replay' for n in main_calls)
    checks += 3
    result = {'passed': True, 'checks': checks, 'cpu_only': True, 'gpu_initialized': False,
              'dependency_imports': [], 'rows': ROWS, 'patterns': PATTERNS, 'source_pins': manifest,
              'fixed_tactics': catalogue, 'local_source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in here.glob('*.py')},
              'gpu_qualified': False, 'official_throughput_score': None}
    (here / 'cpu-evidence.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ('source_pins', 'fixed_tactics', 'local_source_sha256')}))


if __name__ == '__main__':
    main()
