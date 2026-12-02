#!/usr/bin/env python3
"""Structural candidate tests only; no torch, vLLM, subprocess or CUDA imports."""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('candidate_builder', HERE/'build_candidate.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def baseline():
    p = Path('/tmp/agentxparentsrc-agentx-peak006-prefillinterval8-sharedadmission6144-20261127.json')
    c = json.loads(p.read_text())
    old = c['id']
    new = 'agentx-2000-structural-fixture'
    c = json.loads(json.dumps(c).replace(old, new))
    c['id'] = new
    c['gpu_ids'] = [0,1,2,3]
    c['environment']['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'
    builder.set_option(c['argv'], '--port', '18121')
    return c


def expect_failure(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('Expected fail-closed validation')


def main():
    c = baseline()
    raw = json.dumps(c).encode()
    original = copy.deepcopy(c)
    output = {}
    for mode in ('buffered','buffered-readykv'):
        x = builder.prepare(c, hashlib.sha256(raw).hexdigest(), mode, 'agentx-2000-test-'+mode, builder.WORK/'cache-candidates')
        assert c == original, 'Builder mutated baseline'
        kv = json.loads(builder.option(x['argv'],'--kv-transfer-config'))
        tier, = kv['kv_connector_extra_config']['secondary_tiers']
        assert tier['type'] == 'AgentXBufferedFileSystemTierManager'
        assert tier['backpressure']['min_free_bytes'] == 128*2**30
        assert tier['backpressure']['root_dir'] == tier['root_dir']
        assert x['gpu_ids'] == [0,1,2,3] and x['environment']['CUDA_VISIBLE_DEVICES'] == '0,1,2,3'
        assert x['environment']['PYTHONPATH'].split(':')[0] == str(builder.WORK/'cache-candidates/runtime/patches')
        assert builder.option(x['argv'],'--scheduler-cls') == (
            'task4_agentx_ready_kv_prefill.ReadyKVPrefillScheduler' if mode.endswith('readykv')
            else builder.option(c['argv'],'--scheduler-cls'))
        changed = copy.deepcopy(x['argv'])
        at = changed.index('--kv-transfer-config')
        del changed[at:at+2]
        builder.set_option(changed,'--scheduler-cls',builder.option(c['argv'],'--scheduler-cls'))
        # Every other server argument is byte-identical apart from this generation's paths.
        changed = [v.replace(x['id'],c['id']) for v in changed]
        assert changed == c['argv']
        output[mode] = {'preserved_other_argv':True,'protected_GPU_guard':True,'source_weights_or_runner_changes':False}
    for field,value in [('gpu_ids',[4,5,6,7])]:
        bad = copy.deepcopy(c);bad[field] = value
        expect_failure(lambda:builder.prepare(bad,'x','buffered','agentx-2000-bad',builder.WORK/'cache-candidates'))
    bad=copy.deepcopy(c);bad['environment']['CUDA_VISIBLE_DEVICES']='4,5,6,7'
    expect_failure(lambda:builder.prepare(bad,'x','buffered','agentx-2000-bad',builder.WORK/'cache-candidates'))
    bad=copy.deepcopy(c);builder.set_option(bad['argv'],'--port','8001')
    expect_failure(lambda:builder.prepare(bad,'x','buffered','agentx-2000-bad',builder.WORK/'cache-candidates'))
    bad=copy.deepcopy(c);q=json.loads(builder.option(bad['argv'],'--speculative-config'));q['num_speculative_tokens']=5
    builder.set_option(bad['argv'],'--speculative-config',json.dumps(q))
    expect_failure(lambda:builder.prepare(bad,'x','buffered','agentx-2000-bad',builder.WORK/'cache-candidates'))
    for name,digest in builder.SOURCE_PINS.items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
    assert not any(k in sys.modules for k in ('torch','vllm','triton'))
    print(json.dumps({'structural_groups_passed':7,'variants':output,'imports_GPU_stack':False,'GPU_or_service_tests':False},indent=2))


if __name__ == '__main__':
    main()
