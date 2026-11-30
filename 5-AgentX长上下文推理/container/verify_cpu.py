#!/usr/bin/env python3
"""Small protocol fixtures; no network, torch, GPU, Docker or server writes."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

P=Path(__file__).resolve().parent
def load(name):
    spec=importlib.util.spec_from_file_location(name,P/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
launch=load('launch');bench=load('bench_remote');audit=load('verify_archive')
passed=[]
def must_fail(fn):
    try:fn()
    except (ValueError,RuntimeError,FileNotFoundError):return
    raise AssertionError('Expected rejection')

archive=Path('/tmp/agentx-selected-sources.json')
if archive.is_file():sources=json.loads(archive.read_text())
else:
    # Published checkout stores identical original evidence locally.
    root=P.parent;peak='agentx-peak006-prefillinterval8-sharedadmission6144-20261127'
    keys=['configs/'+peak+'.json','results/'+peak+'/agentx-all-levels-historical/result.json']
    sources={key:(root/key).read_text() for key in keys}
key='configs/'+launch.PEAK+'.json';cfg=json.loads(sources[key])
with tempfile.TemporaryDirectory(prefix='agentx-publication-cpu-') as tmp:
    root=Path(tmp);(root/'configs').mkdir();(root/'results'/launch.PEAK).mkdir(parents=True)
    (root/'configs'/(launch.PEAK+'.json')).write_text(json.dumps(cfg))
    (root/'results'/launch.PEAK/'effective-config.json').write_text(json.dumps(cfg))
    result=launch.plan(root,8123,'cpu-fixture')
    assert result['argv'][result['argv'].index('--host')+1]=='0.0.0.0'
    assert result['argv'][result['argv'].index('--port')+1]=='8123'
    assert result['environment']['CUDA_VISIBLE_DEVICES']=='0,1,2,3'
    assert result['environment']['TASK4_LAUNCH_GENERATION']=='cpu-fixture'
    assert result['environment']['TASK4_WORKLOAD_SNAPSHOT_ROOT'].endswith('/published-runs/cpu-fixture/workload-snapshots')
    assert result['argv'][result['argv'].index('--scheduler-cls')+1]==cfg['argv'][cfg['argv'].index('--scheduler-cls')+1]
    passed.append('exact archived plan; only container endpoint/visibility/new output identity changed')
    must_fail(lambda:launch.plan(root,80));must_fail(lambda:launch.execute(root,result))
    passed.append('invalid port and noncanonical execute rejected before GPU')
    assert bench.payload('https://model.example/v1')['concurrency']==[1,4,8,32,64]
    assert bench.payload('https://model.example/v1','c64')['concurrency']==[64]
    must_fail(lambda:bench.payload('https://user:secret@model.example/v1'))
    must_fail(lambda:bench.payload('https://model.example/v1?api_key=secret'))
    assert bench.redact(b'benchtoken/modeltoken',['benchtoken','modeltoken'])==b'[REDACTED]/[REDACTED]'
    passed.append('remote payload selectors, secret-free endpoint and evidence redaction')
    actual=json.loads(sources['results/'+launch.PEAK+'/agentx-all-levels-historical/result.json'])
    assert all(bench.contract(actual,'full').values())
    changed=copy.deepcopy(actual);changed['benchmark']['runner_sha256']='0'*64
    assert not all(bench.contract(changed,'full').values())
    assert not all(bench.contract(actual,'c64').values())
    passed.append('real archived contract accepted; drift and wrong selector rejected')
    (root/'data').mkdir();(root/'data/a.py').write_text('x=1\n')
    (root/'SOURCE-MANIFEST.json').write_text(json.dumps([dict(path='data/a.py',bytes=4,sha256=audit.digest(root/'data/a.py'))]))
    (root/'results'/launch.PEAK/'agentx-all-levels-historical').mkdir()
    (root/'results'/launch.PEAK/'agentx-all-levels-historical/service-lock.json').write_text(json.dumps({'snapshot':{'sources':{str(audit.CANONICAL/'data/a.py'):audit.digest(root/'data/a.py')}}}))
    (root/'references').mkdir();(root/'references/materialized-fc1-gate.json').write_text(json.dumps({'status':'phase1_GPU_byte_exact_gate_passed','cases':[{}]*21}))
    assert audit.verify_archive(root)['passed']
    (root/'data/a.py').write_text('x=2\n');must_fail(lambda:audit.verify_archive(root))
    must_fail(lambda:audit.inside(root,'../outside'))
    passed.append('SOURCE manifest, mapped source and required gate; tamper/traversal rejected')
    # Tiny ledger proves failures count and completed-time denominator stay in.
    d=root/'fixture';d.mkdir()
    rows=[dict(point='concurrency=64',measured=True,start=30,e2e=120,in_tokens=10,cached_tokens=0,out_tokens=1024,target_osl=1024,window_out_tokens=1000,input_usage_known=True,output_usage_known=True,cache_usage_known=True),dict(point='concurrency=64',measured=True,start=40,e2e=140,err='http502')]
    r={'points':[dict(load='concurrency=64',requests_ok=1,requests_err=1,agg={'output_tps_window':1000/1200,'output_tps':1024/150})]}
    (d/'result.json').write_text(json.dumps(r));(d/'requests.jsonl').write_text('\n'.join(json.dumps(x) for x in rows)+'\n')
    got=bench.audit_accounting(d);assert got['accounting_verified'] and not got['all_zero_failure'] and got['points'][0]['formal_failures']==1
    passed.append('raw window/full formula preserves formal failure and tail')
assert not {'torch','vllm','triton'}&sys.modules.keys()
print(json.dumps({'passed':len(passed),'groups':passed,'network_used':False,'GPU_probed':False,'container_built':False},indent=2))
