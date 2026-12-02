#!/usr/bin/env python3
"""Prepare an isolated AgentX cache candidate; never launch a process or touch CUDA."""
from pathlib import Path
import argparse
import copy
import datetime
import hashlib
import json
import re
import uuid

ROOT = Path('/home/zoujiarui/aiinfra/task4')
WORK = ROOT / 'work/agentx-c64-gpu0123-20261130'
EXPECTED_GPU = [0, 1, 2, 3]
SOURCE_PINS = {
    'runtime/patches/task4_agentx_buffered_fs.py': '252f5e4273783ec856b7c0a82a2efd6978792e01d4de00740aa07ac304ae9cde',
    'runtime/patches/task4_agentx_fs_capacity.py': 'a4f24f01fa375d0ef0a146c3eba0d89501a3dbfe86183ed8181130dbd8c433ed',
    'runtime/patches/task4_agentx_ready_kv_prefill.py': '8e8a158e6322d616fa9cb4afba4feb6b670811c32e491785e4e0eff6d222fee1',
}


def option(argv, name):
    assert argv.count(name) == 1, 'Expected one option: ' + name
    return argv[argv.index(name) + 1]


def set_option(argv, name, value):
    assert argv.count(name) <= 1
    if name in argv:
        argv[argv.index(name) + 1] = value
    else:
        argv.extend([name, value])


def prepare(baseline, baseline_sha256, variant, run_id, overlay_root):
    assert variant in ('buffered', 'buffered-readykv')
    assert re.fullmatch(r'agentx-2000-[A-Za-z0-9_-]+', run_id)
    assert baseline['gpu_ids'] == EXPECTED_GPU, 'Baseline must already target physical GPUs 0-3'
    assert baseline['environment']['CUDA_VISIBLE_DEVICES'] == '0,1,2,3'
    assert option(baseline['argv'], '--port') == '18121'
    assert option(baseline['argv'], '--gpu-memory-utilization') == '0.88'
    assert option(baseline['argv'], '--scheduler-cls') == 'task4_agentx_shared_prefill_6144.SharedPrefill6144Scheduler'
    assert option(baseline['argv'], '--prefill-schedule-interval') == '8'
    assert option(baseline['argv'], '--kv-offloading-size') == '96'
    assert option(baseline['argv'], '--kv-offloading-backend') == 'native'
    assert option(baseline['argv'], '--max-num-batched-tokens') == '8576'
    assert option(baseline['argv'], '--max-num-seqs') == '32'
    assert json.loads(option(baseline['argv'], '--speculative-config'))['num_speculative_tokens'] == 4
    assert option(baseline['argv'], '--max-model-len') == '327680'
    assert Path(option(baseline['argv'], '--served-model-name')).name == 'deepseek-v4-flash'
    assert 'DeepSeek-V4-Flash-0731' in ' '.join(baseline['argv'])
    assert Path(overlay_root).is_absolute() and Path(overlay_root).is_relative_to(WORK)
    assert '--kv-transfer-config' not in baseline['argv'], 'Expected native CPU-only control'

    cfg = copy.deepcopy(baseline)
    old_id = cfg['id']
    # Only generation-specific evidence paths are rebased. Shared cache/venv/model paths stay fixed.
    def rebase(value):
        if isinstance(value, str):
            return value.replace(old_id, run_id)
        if isinstance(value, list):
            return [rebase(v) for v in value]
        if isinstance(value, dict):
            return {k: rebase(v) for k, v in value.items()}
        return value
    for key in ('argv', 'environment', 'log'):
        cfg[key] = rebase(cfg[key])
    cfg['id'] = run_id
    cfg['created_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    cfg['reference_pid'] = None
    result = ROOT / 'results' / run_id
    assert Path(cfg['log']).parent == result
    generation = run_id
    env = cfg['environment']
    for key in ('TASK4_WORKLOAD_GENERATION', 'TASK4_WORKLOAD_SNAPSHOT_DIR', 'TASK3_PHASE_RUN_DIR'):
        env.pop(key, None)
    env['TASK4_LAUNCH_GENERATION'] = generation
    overlay_path = str(Path(overlay_root) / 'runtime/patches')
    env['PYTHONPATH'] = overlay_path + ':' + env.get('PYTHONPATH', '')
    shared_root = str(result / 'shared-kv')
    tier = {
        'type': 'AgentXBufferedFileSystemTierManager',
        'module_path': 'task4_agentx_buffered_fs',
        'root_dir': shared_root,
        'n_read_threads': 4,
        'n_write_threads': 4,
        'locality': 'LOCAL',
        'backpressure': {
            'backpressure_cls': 'task4_agentx_fs_capacity.AgentXFileSystemCapacityDetector',
            'root_dir': shared_root,
            'min_free_bytes': 128 * 2**30,
        },
    }
    kv = {
        'kv_connector': 'OffloadingConnector', 'kv_role': 'kv_both',
        'kv_connector_extra_config': {'spec_name': 'TieringOffloadingSpec', 'secondary_tiers': [tier]},
    }
    set_option(cfg['argv'], '--kv-transfer-config', json.dumps(kv, separators=(',', ':')))
    if variant == 'buffered-readykv':
        set_option(cfg['argv'], '--scheduler-cls', 'task4_agentx_ready_kv_prefill.ReadyKVPrefillScheduler')
    cfg.setdefault('changes', []).append('Generation-isolated native buffered shared KV filesystem with 128 GiB free-space store reserve.')
    if variant == 'buffered-readykv':
        cfg['changes'].append('Use existing ReadyKV short-tail admission without changing the ordinary 6144-token prefill budget.')
    cfg.setdefault('provenance', {}).update({
        'cache_candidate_baseline_id': old_id,
        'cache_candidate_baseline_sha256': baseline_sha256,
        'cache_candidate_variant': variant,
        'cache_candidate_source_pins': SOURCE_PINS,
        'cache_candidate_generation': generation,
        'cache_candidate_status': 'Prepared only; no GPU correctness, performance or formal score established.',
    })
    assert cfg['gpu_ids'] == EXPECTED_GPU and env['CUDA_VISIBLE_DEVICES'] == '0,1,2,3'
    assert json.loads(option(cfg['argv'], '--speculative-config')) == json.loads(option(baseline['argv'], '--speculative-config'))
    assert option(cfg['argv'], '--compilation-config') == option(baseline['argv'], '--compilation-config')
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--variant', choices=('buffered', 'buffered-readykv'), required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--overlay-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    for name, expected in SOURCE_PINS.items():
        assert hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest() == expected, name
    raw = args.baseline.read_bytes()
    cfg = prepare(json.loads(raw), hashlib.sha256(raw).hexdigest(), args.variant, args.run_id, args.overlay_root)
    with args.output.open('x') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({'output': str(args.output), 'sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(), 'GPU_run': False}))


if __name__ == '__main__':
    main()
