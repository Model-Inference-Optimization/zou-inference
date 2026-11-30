#!/usr/bin/env python3
"""Pinned official Synthetic C64 remote client. Default dry-run has no network/GPU/key reads."""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError,URLError
from urllib.parse import quote,urlsplit
from urllib.request import Request,urlopen

PROFILE='synthetic-v1'
PROFILE_SHA='827e3f91f5f3279efe253243364a38c836112fe48f501eb1f48aa045024cbaaf'
RUNNER_SHA='6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392'
ARTIFACTS=('result.json','requests.jsonl','report.html','chart.png','benchmark.json','config.toml','runner.json','runner.log')
SECRET_FIELDS={'api_key','token','authorization','bench_api_token','access_token','refresh_token','password'}


def safe(value,secrets=()):
    if isinstance(value,dict):return {k:('[REDACTED]' if k.lower() in SECRET_FIELDS else safe(v,secrets)) for k,v in value.items()}
    if isinstance(value,list):return [safe(v,secrets) for v in value]
    if isinstance(value,str):
        for secret in secrets:
            if secret:value=value.replace(secret,'[REDACTED]')
    return value


def request(url,token,body=None):
    headers={'Authorization':'Bearer '+token}
    data=None
    if body is not None:headers['Content-Type']='application/json';data=json.dumps(body).encode()
    with urlopen(Request(url,data=data,headers=headers),timeout=180) as response:return response.read()


def validate_url(url):
    u=urlsplit(url)
    if u.scheme not in ('http','https') or not u.hostname or u.username or u.password or u.query or u.fragment:
        raise ValueError('Use an HTTP(S) base URL without credentials/query/fragment')
    return url.rstrip('/')


def payload(model_url):
    return {'profile':PROFILE,'url':validate_url(model_url),'model':'deepseek-v4-flash',
            'gpus':4,'concurrency':[64],'seed':42,'continuous_usage':True}


def write_json(path,value,secrets):
    path.write_text(json.dumps(safe(value,secrets),indent=2)+'\n')


def active_jobs(raw,endpoint):
    jobs=raw.get('jobs',raw) if isinstance(raw,dict) else raw
    if not isinstance(jobs,list):raise ValueError('Unknown jobs schema; no submission')
    return [j for j in jobs if isinstance(j,dict) and j.get('status') not in ('completed','failed','cancelled','canceled')
            and str(j.get('url') or j.get('spec',{}).get('url') or j.get('request',{}).get('url') or j.get('config',{}).get('url') or '').rstrip('/')==endpoint]


def validate_result(result):
    identity=result.get('benchmark',{})
    if identity.get('profile')!=PROFILE or identity.get('profile_sha256')!=PROFILE_SHA or identity.get('runner_sha256')!=RUNNER_SHA or identity.get('assets_sha256')!={}:
        raise ValueError('Returned profile/runner/assets changed; raw artifacts retained')
    params=identity.get('parameters',{})
    checks={'concurrency':[64],'duration_s':120.0,'warmup_s':30.0,'output_tokens':1024,
            'continuous_usage':True,'shared_prefix':0.0,'thinking':False,'temperature':0.0,'seed':42}
    if any(params.get(k)!=v for k,v in checks.items()):raise ValueError('Returned measurement parameters changed')
    return True


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-url',required=True)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--execute',action='store_true')
    a=ap.parse_args();body=payload(a.model_url)
    if not a.execute:
        print(json.dumps({'execute':False,'submission':body,'expected_profile_sha256':PROFILE_SHA,
                          'expected_runner_sha256':RUNNER_SHA,'expected_assets_sha256':{},
                          'expected_actual_usage':{'input_tokens':4100,'output_tokens':1024,'cached_tokens':0},
                          'network_used':False,'gpu_initialized':False},indent=2));return
    if a.out is None:raise ValueError('Use a fresh --out directory')
    base=validate_url(os.environ['BENCH_URL']);token=os.environ['BENCH_API_TOKEN']
    modelkey=os.environ.get('MODEL_API_KEY','');secrets=(token,modelkey)
    profiles=json.loads(request(base+'/v1/profiles',token))['profiles']
    profile=next((x for x in profiles if x.get('id')==PROFILE),None)
    if not profile or profile.get('sha256')!=PROFILE_SHA:raise ValueError('Official profile changed; no job submitted')
    if active_jobs(json.loads(request(base+'/v1/jobs?limit=50',token)),body['url']):raise ValueError('Active benchmark for this endpoint; no job submitted')
    a.out.mkdir(parents=True,exist_ok=False)
    write_json(a.out/'profile.json',profile,secrets)
    write_json(a.out/'intent.json',{'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
                'submission':body,'post_attempted_once':True,'note':'If POST fails or times out, inspect remote jobs before any new submission; do not retry blindly.'},secrets)
    # Exactly one POST. A transport error leaves durable intent and is not retried.
    job=json.loads(request(base+'/v1/jobs',token,{**body,'api_key':modelkey}))
    write_json(a.out/'submission.json',job,secrets)
    url=base+'/v1/jobs/'+quote(job['id'],safe='');deadline=time.monotonic()+7200
    while time.monotonic()<deadline:
        status=json.loads(request(url+'?wait_s=30',token));write_json(a.out/'status.json',status,secrets)
        if status.get('id')!=job['id'] or status.get('spec',{}).get('url')!=body['url'] or status.get('spec',{}).get('profile')!=PROFILE:
            raise ValueError('Remote job identity changed; saved artifacts retained')
        if status.get('status') in ('completed','failed','cancelled','canceled'):break
        time.sleep(1)
    else:raise RuntimeError('Wait timed out; retained job ID and intent, no resubmission')
    manifest={};errors=[]
    for name in ARTIFACTS:
        try:data=request(url+'/artifacts/'+name,token)
        except HTTPError as error:
            errors.append({'artifact':name,'http_status':error.code});continue
        original=hashlib.sha256(data).hexdigest();stored=data
        if name=='chart.png' and any(secret and secret.encode() in data for secret in secrets):
            errors.append({'artifact':name,'error':'credential byte sequence in binary; not persisted'});continue
        if name!='chart.png':
            decoded=data.decode('utf-8')
            if name.endswith('.json'):
                parsed=json.loads(decoded);clean=safe(parsed,secrets)
                if clean!=parsed:stored=(json.dumps(clean,indent=2)+'\n').encode()
            elif name.endswith('.jsonl'):
                parsed=[json.loads(line) for line in decoded.splitlines() if line.strip()];clean=safe(parsed,secrets)
                if clean!=parsed:stored=('\n'.join(json.dumps(line) for line in clean)+'\n').encode()
            else:stored=safe(decoded,secrets).encode()
        (a.out/name).write_bytes(stored)
        manifest[name]={'source_sha256':original,'stored_sha256':hashlib.sha256(stored).hexdigest(),'redacted_or_formatted':data!=stored,'bytes':len(stored)}
    write_json(a.out/'artifact-manifest.json',{'artifacts':manifest,'download_errors':errors},secrets)
    if errors or set(manifest)!=set(ARTIFACTS):raise ValueError('Incomplete artifacts; all available failure evidence retained')
    if status.get('status')!='completed':raise ValueError('Job did not complete successfully; failure artifacts retained')
    if not (a.out/'result.json').exists():raise ValueError('Job has no result.json; failure artifacts retained')
    result=json.loads((a.out/'result.json').read_text());validate_result(result)
    spec=importlib.util.spec_from_file_location('synthetic_raw_audit',Path(__file__).with_name('audit_result.py'))
    auditor=importlib.util.module_from_spec(spec);spec.loader.exec_module(auditor)
    accounting=auditor.audit(a.out)
    write_json(a.out/'accounting-verified.json',accounting,secrets)
    print(json.dumps({'job':job['id'],'status':status['status'],'valid':result.get('valid'),
                     'directory':str(a.out),'artifacts_downloaded':len(manifest),
                     'accounting':accounting},indent=2))


if __name__=='__main__':
    try:main()
    except HTTPError as error:raise SystemExit('Benchmark HTTP '+str(error.code)+'; credentials not echoed; inspect saved intent before retry')
    except URLError:raise SystemExit('Benchmark transport failure; credentials not echoed; inspect saved intent before retry')
