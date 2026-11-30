#!/usr/bin/env python3
"""Pinned AgentX remote-bench client. Default dry run: no credentials or network.

This is a client for an existing authorized bench service, not an offline runner.
Only --run submits. Ambiguous POSTs are never retried; evidence is preserved.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request,urlopen

PROFILE='agentx-256k-v1'
PROFILE_SHA='ffaee4ffce903607faa750dd8d0ab93657395e6f12d8d8fe6e04fe517828d004'
RUNNER_SHA='6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392'
ASSETS={'agentx/data/traces_256k.jsonl':'e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef','agentx/agentx.toml':'dbbafe3600433470fd15c3133c940ce66237d6dfc20be209c13624a830e89a7c'}
ARTIFACTS=('result.json','runner.json','requests.jsonl','runner.log','report.html','chart.png','config.toml','benchmark.json')
TERMINAL={'completed','failed','cancelled','canceled'}

def endpoint(value):
    p=urlsplit(value)
    if p.scheme not in ('http','https') or not p.hostname or p.username or p.password or p.query or p.fragment:raise ValueError('Use endpoint without credentials, query or fragment')
    return value.rstrip('/')

def payload(model_url,levels='full'):
    if levels not in ('full','c64'):raise ValueError('Use full or c64 levels')
    return dict(profile=PROFILE,url=endpoint(model_url),model='deepseek-v4-flash',gpus=4,
                concurrency=[1,4,8,32,64] if levels=='full' else [64],continuous_usage=True)

def redact(data,secrets):
    for secret in secrets:
        if secret:data=data.replace(secret.encode(),b'[REDACTED]')
    return data

def fetch(url,token,body=None):
    headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'}
    with urlopen(Request(url,data=None if body is None else json.dumps(body).encode(),headers=headers),timeout=90) as response:return response.read()

def contract(result,levels):
    b=result['benchmark'];params=b['parameters']
    checks={'profile':b.get('profile')==PROFILE,'profile_SHA':b.get('profile_sha256')==PROFILE_SHA,
        'runner_SHA':b.get('runner_sha256')==RUNNER_SHA,'assets_SHA':b.get('assets_sha256')==ASSETS,
        'concurrency':params.get('concurrency')==([1,4,8,32,64] if levels=='full' else [64]),
        'continuous_usage':result['config']['api'].get('continuous_usage') is True}
    for name,want in {'suite':'agentx','agentx_dataset':'256k','mode':'concurrency','arrival':'poisson','rate':[0.5,1.0,2.0],'max_inflight':128,'warmup_requests_per_lane':10,'warmup_timeout_s':1800,'duration_s':1200,'drain_s':300,'cooldown_s':30,'think_scale':1,'output_mode':'exact','thinking':False,'temperature':0,'seed':42}.items():checks[name]=params.get(name)==want
    workload=result['config']['workload']
    for name,want in {'primer':True,'subagents':True,'history':'recorded'}.items():checks[name]=workload.get(name)==want
    return checks

def audit_accounting(directory):
    result=json.loads((directory/'result.json').read_text());rows=[json.loads(x) for x in (directory/'requests.jsonl').read_text().splitlines() if x.strip()];points=[]
    for point in result['points']:
        formal=[r for r in rows if r.get('measured') is True and r['point']==point['load']]
        ok=[r for r in formal if not r.get('err')];errors=[r for r in formal if r.get('err')]
        non=[r for r in rows if r.get('measured') is False and r['point']==point['load']]
        if not formal or not ok:raise ValueError('No complete measured success cohort')
        if any(not all(r.get(k) is True for k in ('input_usage_known','output_usage_known','cache_usage_known')) for r in ok):raise ValueError('Unknown success usage preserved')
        if any(r.get('window_out_tokens') is None or r.get('out_tokens')!=r.get('target_osl') for r in ok):raise ValueError('Missing cutoff/exact output evidence')
        wall=max(r['start']+r['e2e'] for r in formal)-min(r['start'] for r in formal)
        window=sum(r['window_out_tokens'] for r in ok)/1200;complete=sum(r['out_tokens'] for r in ok)/wall
        if not math.isclose(window,point['agg']['output_tps_window'],rel_tol=1e-8) or not math.isclose(complete,point['agg']['output_tps'],rel_tol=1e-8):raise ValueError('Raw throughput differs')
        if len(ok)!=point['requests_ok'] or len(errors)!=point['requests_err']:raise ValueError('Raw request count differs')
        points.append(dict(load=point['load'],window_tok_s=window,complete_tok_s=complete,success=len(ok),formal_failures=len(errors),nonmeasured_failures=sum(bool(r.get('err')) for r in non)))
    return {'accounting_verified':True,'points':points,'all_zero_failure':all(p['formal_failures']==p['nonmeasured_failures']==0 for p in points),'quality_equivalence':False}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model-url',default=None);p.add_argument('--levels',choices=['full','c64'],default='full');p.add_argument('--out',type=Path);p.add_argument('--run',action='store_true');a=p.parse_args()
    body=payload(a.model_url or os.environ.get('MODEL_URL','http://127.0.0.1:8001/v1'),a.levels)
    if not a.run:
        print(json.dumps({'run':False,'submission':body,'expected_profile_sha256':PROFILE_SHA,'expected_runner_sha256':RUNNER_SHA,'expected_asset_sha256':ASSETS,'network_used':False,'credentials_read':False,'gpu_probed':False},indent=2));return 0
    if a.out is None:raise ValueError('Use fresh --out directory')
    if not (a.model_url or os.environ.get('MODEL_URL')):raise ValueError('Set bench-reachable MODEL_URL or --model-url for execution')
    base=endpoint(os.environ['BENCH_URL']);token=os.environ['BENCH_TOKEN'];model_key=os.environ.get('MODEL_API_KEY','');secrets=[token,model_key]
    profiles=json.loads(fetch(base+'/v1/profiles',token))['profiles'];profile=next(x for x in profiles if x['id']==PROFILE)
    if profile.get('sha256')!=PROFILE_SHA:raise ValueError('Profile SHA changed; job not submitted')
    a.out.mkdir(parents=True,exist_ok=False)
    def save(name,raw):
        clean=redact(raw,secrets)
        if name=='chart.png' and clean!=raw:raise ValueError('Credential bytes in binary artifact')
        (a.out/name).write_bytes(clean);return clean
    intent=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),request=body,expected_runner=RUNNER_SHA,expected_assets=ASSETS,post_retry=False)
    save('submission-intent.json',json.dumps(intent,indent=2).encode())
    # Exactly one POST; on transport ambiguity keep intent and stop.
    raw=fetch(base+'/v1/jobs',token,dict(body,api_key=model_key));save('submission.json',raw);job=json.loads(raw);jid=job['id']
    if not re.fullmatch('[0-9a-f]{32}',jid):raise ValueError('Unexpected job ID; receipt preserved in intent directory')
    url=base+'/v1/jobs/'+jid;deadline=time.monotonic()+43200
    while time.monotonic()<deadline:
        status=json.loads(fetch(url+'?wait_s=30',token))
        if status['id']!=jid:raise ValueError('Cross-job status rejected')
        save('terminal-or-latest-status.json',json.dumps(status,indent=2).encode())
        if status['status'] in TERMINAL:break
        time.sleep(1)
    else:raise RuntimeError('Wait timed out; saved job ID retained, no duplicate submission')
    manifest=[];missing=[]
    for name in ARTIFACTS:
        try:raw=fetch(url+'/artifacts/'+name,token)
        except HTTPError as error:missing.append(dict(name=name,http=error.code));continue
        stored=save(name,raw);manifest.append(dict(name=name,bytes=len(stored),source_sha256=hashlib.sha256(raw).hexdigest(),stored_sha256=hashlib.sha256(stored).hexdigest(),redacted=stored!=raw))
    save('artifact-manifest.json',json.dumps(manifest,indent=2).encode())
    save('collection-status.json',json.dumps(dict(job_id=jid,status=status['status'],missing=missing,complete=not missing),indent=2).encode())
    if missing:raise RuntimeError('Missing artifacts preserved; no comparable score claim')
    result=json.loads((a.out/'result.json').read_text());checks=contract(result,a.levels)
    save('contract-check.json',json.dumps(checks,indent=2).encode())
    if not all(checks.values()):raise ValueError('Runner/asset/workload changed; raw result retained, no comparable score claim')
    accounting=audit_accounting(a.out);save('accounting-verified.json',json.dumps(accounting,indent=2).encode())
    print(json.dumps(dict(job=jid,status=status['status'],valid=result.get('valid'),directory=str(a.out),**accounting),indent=2))
    return 0 if status['status']=='completed' and result.get('valid') and accounting['all_zero_failure'] else 1

if __name__=='__main__':
    try:raise SystemExit(main())
    except HTTPError as error:raise SystemExit('Benchmark HTTP '+str(error.code)+'; evidence retained; credentials not echoed')
