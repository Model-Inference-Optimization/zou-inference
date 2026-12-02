"""Exact nativeDBOv5 + immutable ragged/tiled source composition; no launch."""
import argparse
import json
from pathlib import Path
from raggedtiled.contracts import (PARENT, RAGGED, TILED, PACKAGE, WORKER,
                                   RAGGED_SHA, TILED_SHA, load, sha, require, tiled_receipt)


def build(run, prefill_gate, decode_gate, fc1_gate, admission_receipt, tiled_gate):
    gate = tiled_receipt(tiled_gate)
    parent = load('_combined_original_native_build', PARENT / 'build_config.py')
    config = parent.build(run, prefill_gate, decode_gate, fc1_gate, admission_receipt)
    argv = config['argv']
    env = config['environment']
    worker_index = argv.index('--worker-extension-cls') + 1
    require(argv[worker_index] == 'nativedbo.worker.NativeDBOWorker' and env.get('VLLM_DBO_COMM_SMS') == '0',
            'Exact V5 parent identity and zero SM reservation')
    argv[worker_index] = WORKER
    argv[1] = str(PACKAGE / 'entry.py')
    env['PYTHONPATH'] = ':'.join(map(str, (PACKAGE, RAGGED, TILED))) + ':' + env['PYTHONPATH']
    env.update(TASK4_RAGGED_TILED='1', TASK4_RAGGED_TILED_SHA256=sha(PACKAGE / 'manifest.json'),
               TASK4_NATIVE_RAGGED='1', TASK4_NATIVE_RAGGED_SHA256=RAGGED_SHA,
               TASK4_TILED_DECODE='1', TASK4_TILED_DECODE_SHA256=TILED_SHA,
               TASK4_TILED_DECODE_GATE=gate['path'], TASK4_TILED_DECODE_GATE_SHA256=gate['sha256'])
    config['provenance']['ragged_tiled'] = dict(
        fresh_combined_worker=True, native_parent_init_once=True,
        ragged_manifest=RAGGED_SHA, tiled_manifest=TILED_SHA, tiled_gate=gate,
        actual_perlane_EP_counts=True, interrank_padding=False, pure_decode_max_rows=192,
        decode_native_called_once=True, prefill_parent_unchanged=True,
        private_tiled_streams=8, numerical_limits=dict(relative_l2_max=.03, cosine_min=.999),
        parents_individually_runtime_unqualified=True, combined_runtime_qualified=False,
        formal_eligible=False)
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    for flag in ('prefill-gate', 'decode-gate', 'fc1-gate', 'admission-receipt', 'tiled-gate', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    value = build(args.run_id, args.prefill_gate, args.decode_gate, args.fc1_gate,
                  args.admission_receipt, args.tiled_gate)
    with args.output.open('x') as stream:
        json.dump(value, stream, indent=2)
