"""Default-inert actual source/receipt/origin check; no vLLM/CUDA import."""
import argparse
import importlib.machinery
import json
import sys
from pathlib import Path
from raggedtiled.contracts import (W, PARENT, RAGGED, TILED, PACKAGE, WORKER,
                                   verify, tiled_receipt, load, sha, require)
import build_config


def origin(module, paths):
    search = [str(path) for path in paths]
    parts = module.split('.')
    for index in range(len(parts)):
        name = '.'.join(parts[:index+1])
        spec = importlib.machinery.PathFinder.find_spec(name, search)
        require(spec is not None, 'Actual module missing ' + name)
        if index < len(parts)-1:
            require(spec.submodule_search_locations is not None, 'Expected package ' + name)
            search = list(spec.submodule_search_locations)
    return Path(spec.origin).resolve()


def check(config):
    value = json.loads(config.read_text())
    env, argv = value['environment'], value['argv']
    require(env.get('VLLM_DBO_COMM_SMS') == '0', 'Exact zero SM reservation required')
    expected = build_config.build(value['id'], Path(env['TASK4_STABLE_CUTOFF_GATE']),
        Path(env['TASK4_STABLE_DECODE_GATE']), Path(env['TASK4_EP_DIAG_FC1_GATE']),
        Path(env['TASK4_MOE_ADMISSION_RECEIPT']), Path(env['TASK4_TILED_DECODE_GATE']))
    require(value == expected, 'Actual combined config/receipt builder equality')
    locked = verify(env['TASK4_RAGGED_TILED_SHA256'])
    paths = [Path(part) for part in env['PYTHONPATH'].split(':') if part]
    wanted = {
        'raggedtiled.worker': PACKAGE / 'raggedtiled/worker.py',
        'raggeddbo.runtime': RAGGED / 'raggeddbo/runtime.py',
        'tileddecode.runtime': TILED / 'tileddecode/runtime.py',
        'nativedbo.worker': PARENT / 'nativedbo/worker.py',
        'epdiag.integration': W / 'ep-native-deterministic-v2/epdiag/integration.py',
        'fc1det.integration': W / 'ep-deterministic-regquant-v1/fc1det/integration.py',
        'moestream.runtime': W / 'ep-moe-stream-v1/moestream/runtime.py'}
    observed = {}
    for module, expected_path in wanted.items():
        actual = origin(module, paths)
        require(actual == expected_path.resolve(), 'Actual module origin collision ' + module)
        observed[module] = dict(path=str(actual), sha256=sha(actual))
    fc1 = load('_combined_checked_fc1', TILED / 'tileddecode/fc1_receipt.py')
    fc1_path = Path(env['TASK4_EP_DIAG_FC1_GATE'])
    fc1.validate_fc1(json.loads(fc1_path.read_text()))
    admission = load('_combined_checked_admission', W / 'ep-moe-stream-v1/moestream/runtime.py')
    admission_receipt = admission.pin_receipt(env['TASK4_MOE_ADMISSION_RECEIPT'], env['TASK4_MOE_ADMISSION_SHA256'])
    gate = tiled_receipt(env['TASK4_TILED_DECODE_GATE'], env['TASK4_TILED_DECODE_GATE_SHA256'])
    require(argv[1] == str(PACKAGE / 'entry.py') and argv[argv.index('--worker-extension-cls')+1] == WORKER,
            'Exact combined early entry and worker')
    from raggedtiled import config_compat
    source = Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm/config/vllm.py')
    config_compat.patch(source.read_text())
    require(not any(name == 'vllm' or name.startswith('vllm.') for name in sys.modules),
            'CPU checker must not import vLLM')
    return dict(passed=True, CPU_source_only=True, GPU_used=False, network=False,
        actual_VllmConfig_instantiated=False, config_sha256=sha(config),
        namespace_origins=observed, source_files=locked, tiled_receipt=gate,
        fc1_receipt=dict(path=str(fc1_path), sha256=sha(fc1_path)), admission_receipt=admission_receipt,
        combined_runtime_qualified=False, formal_eligible=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-config-check', action='store_true')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.cpu_config_check:
        print(json.dumps(dict(check=False, GPU_used=False, network=False, vllm_imported=False)))
    else:
        require(args.config is not None, 'Explicit config required')
        result = check(args.config.resolve())
        if args.output is not None:
            require(args.output.parent.resolve() == W / 'configs' and args.output.name.endswith('.cpu-check.json'),
                    'Own fresh config CPU receipt')
            with args.output.open('x') as stream:
                json.dump(result, stream, indent=2)
        print(json.dumps(result, indent=2))
