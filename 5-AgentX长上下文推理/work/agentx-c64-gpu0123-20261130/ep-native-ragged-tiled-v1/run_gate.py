"""Exact ragged16-request gate plus all-rank tiled status/call activation."""
import argparse
import json
import sys
import types
from pathlib import Path
from raggedtiled.contracts import (W, RAGGED, RAGGED_SHA, PACKAGE, WORKER,
                                   verify, package, sha, require, tiled_receipt)
import build_config

OLD_WORKER = 'raggeddbo.worker.RaggedDBOWorker'
OLD_VERIFY = "verify(env['TASK4_NATIVE_RAGGED_SHA256'])"
NEW_VERIFY = "verify(env['TASK4_RAGGED_TILED_SHA256'])"


def adapted_controller(raw):
    require(raw.count(OLD_WORKER) == 2 and raw.count(OLD_VERIFY) == 1,
            'Exact pinned ragged controller identity anchors')
    changed = raw.replace(OLD_WORKER, WORKER).replace(OLD_VERIFY, NEW_VERIFY, 1)
    require(changed.replace(WORKER, OLD_WORKER).replace(NEW_VERIFY, OLD_VERIFY, 1) == raw,
            'Only reversible combined worker/source identity adaptations')
    return changed


def checked_tiled(row, directory):
    status = row['tiled_decode']
    require(status['active'] and status['qualification_status_ok'] and status['guards']
            and status['error_code'] == 0 and not status['failures']
            and status['rank'] == row['rank'] and status['generation'] == directory.name
            and status['fullwidth'] == 81920 and status['prefill_parent_unchanged'],
            'All4 actual combined tiled sticky status/guards/identity')


def activation(initial, final):
    result = []
    for rank in range(4):
        delta = final[rank]['tiled_decode']['calls'] - initial[rank]['tiled_decode']['calls']
        require(delta > 0, 'Actual tiled decode calls must advance on every rank')
        result.append(dict(rank=rank, tiled_calls_delta=delta))
    return result


def run(directory, fixture):
    summary = dict(passed=False, formal_eligible=False, raw_retained=True,
                   thresholds_relaxed=False, combined_runtime_qualified=False)
    try:
        config = json.loads((directory / 'effective-config.json').read_text())
        env = config['environment']

        def build(run, *args):
            return build_config.build(run, Path(env['TASK4_STABLE_CUTOFF_GATE']),
                Path(env['TASK4_STABLE_DECODE_GATE']), Path(env['TASK4_EP_DIAG_FC1_GATE']),
                Path(env['TASK4_MOE_ADMISSION_RECEIPT']), Path(env['TASK4_TILED_DECODE_GATE']))

        require(config == build(directory.name), 'Exact combined config and actual receipts')
        own = verify(env['TASK4_RAGGED_TILED_SHA256'])
        gate = tiled_receipt(env['TASK4_TILED_DECODE_GATE'], env['TASK4_TILED_DECODE_GATE_SHA256'])
        own[gate['path']] = gate['sha256']
        locked = json.loads((directory / 'source-manifest.json').read_text())
        for path, digest in own.items():
            require(locked.get(path) == digest and sha(path) == digest, 'Combined launch source drift ' + path)
        package(RAGGED, RAGGED_SHA)
        original = RAGGED / 'run_gate.py'
        raw = original.read_text()
        changed = adapted_controller(raw)
        module = types.ModuleType('_combined_original_ragged_gate')
        module.__file__ = str(original)
        exec(compile(changed, str(original), 'exec'), module.__dict__)
        module.WORKER = WORKER
        module.PACKAGE = PACKAGE
        module.verify = verify
        original_load = module.load

        def load(name, path):
            if name == '_native_dbo_current_build':
                return types.SimpleNamespace(build=build)
            return original_load(name, path)

        module.load = load
        original_snapshot = module.snapshot

        def snapshot(path):
            result = original_snapshot(path)
            current = json.loads((path / 'source-manifest.json').read_text())
            for source, digest in own.items():
                require(current.get(source) == digest and sha(source) == digest, 'Combined source drift ' + source)
            return result

        module.snapshot = snapshot
        original_statuses = module.statuses
        stages = {}

        def statuses(path, label):
            rows = original_statuses(path, label)
            for row in rows:
                checked_tiled(row, path)
            stages[label] = rows
            return rows

        module.statuses = statuses
        module.run(directory, fixture)
        advances = activation(stages['initial'], stages['output2'])
        summary.update(passed=True, complete=True, original_ragged16_requests=True,
            all4_bothlane_ragged_MoE_activation=True, all4_tiled_status=True,
            tiled_calls_advance=advances, numerical_limits=dict(relative_l2_max=.03, cosine_min=.999),
            long_output1024_qualified=False, prefix_qualified=False, formal_qualified=False)
        with (directory / 'ragged-tiled-controller-complete.json').open('x') as stream:
            json.dump(summary, stream, indent=2)
        print(json.dumps(summary), flush=True)
    except BaseException as error:
        summary.update(error_type=type(error).__name__, error=str(error))
        with (directory / 'ragged-tiled-controller-failure.json').open('x') as stream:
            json.dump(summary, stream, indent=2)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--service-dir', type=Path)
    parser.add_argument('--fixture', type=Path, default=W / 'configs/k6-quality-prompts-20261130T1014.json')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps(dict(run=False, network=False, GPU_used=False,
            requests=dict(target=8, output=8), all4_ragged_and_tiled_required=True, formal_eligible=False)))
    else:
        require(args.service_dir is not None, 'Explicit owned READY service required')
        run(args.service_dir.resolve(), args.fixture.resolve())
