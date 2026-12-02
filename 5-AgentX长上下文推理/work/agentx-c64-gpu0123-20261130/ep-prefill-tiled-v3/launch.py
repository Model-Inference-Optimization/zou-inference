"""Delegate exact nativeDBOv5 launcher; no signals/resets/stops added."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
from prefilltiled.contracts import BASE as PARENT, verify, require, load, composition_receipt, TILED
import build_config


def launch(config, execute):
    value = json.loads(config.read_text())
    env = value['environment']

    def build(run):
        return build_config.build(run, Path(env['TASK4_STABLE_CUTOFF_GATE']),
            Path(env['TASK4_STABLE_DECODE_GATE']), Path(env['TASK4_EP_DIAG_FC1_GATE']),
            Path(env['TASK4_MOE_ADMISSION_RECEIPT']), Path(env['TASK4_TILED_DECODE_GATE']), Path(env['TASK4_PREFILL_TILED_GATE']))

    require(value == build(value['id']), 'Exact combined builder/config')
    if not execute:
        return dict(execute=False, network=False, GPU_used=False, stop_processes=False)
    saved = sys.modules.get('build_config')
    prior = list(sys.path)
    try:
        sys.path.insert(0, str(PARENT))
        spec = importlib.util.spec_from_file_location('build_config', PARENT / 'build_config.py')
        parent_builder = importlib.util.module_from_spec(spec)
        sys.modules['build_config'] = parent_builder
        spec.loader.exec_module(parent_builder)
        spec = importlib.util.spec_from_file_location('_combined_native_launcher', PARENT / 'launch.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = prior
        if saved is None:
            sys.modules.pop('build_config', None)
        else:
            sys.modules['build_config'] = saved
    module.build_config.build = lambda run, *args: build(run)
    original = module.verify

    def locks(expected_manifest=None):
        locked = original(expected_manifest)
        locked.update(verify(env['TASK4_PREFILL_TILED_SHA256']))
        gate = composition_receipt(env['TASK4_PREFILL_TILED_GATE'], env['TASK4_PREFILL_TILED_GATE_SHA256'])
        locked[gate['path']] = gate['sha256']
        decode_gate=load('_prefill_launch_decode_receipt',TILED/'tileddecode/contracts.py').receipt(env['TASK4_TILED_DECODE_GATE'],env['TASK4_TILED_DECODE_GATE_SHA256'])
        locked[decode_gate['path']]=decode_gate['sha256']
        return locked

    module.verify = locks
    return module.launch(config, True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    print(json.dumps(launch(args.config.resolve(), args.run) if args.config else
        dict(execute=False, network=False, GPU_used=False, stop_processes=False), indent=2))
