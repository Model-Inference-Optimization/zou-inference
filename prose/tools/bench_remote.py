#!/usr/bin/env python3
"""Submit pinned Prose C64 to the existing official benchmark service.

Default dry-run is local and reads no credentials. Execution uses the operator's
BENCH_URL/BENCH_API_TOKEN and an endpoint reachable by that benchmark service.
This is a remote submission client, not the remote runner implementation.
"""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.parse import quote,urlsplit
from urllib.request import Request,urlopen

from audit_result import audit_directory

PROFILE_SHA='6f0866116544c8504fb9d3ade43a29854172a2a21af660d24b0c70212b363af0'
RUNNER_SHA='6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392'
ASSET_SHA='51a9a7fbc18ce21a79ac0bf197ca5a268ef7811f354fbb3979355ade28b33f6c'
ARTIFACTS=('result.json','requests.jsonl','report.html','chart.png','benchmark.json','config.toml','runner.json','runner.log')


def validate_url(value,label):
    endpoint=urlsplit(value)
    if endpoint.scheme not in ('http','https') or not endpoint.hostname or endpoint.username is not None or endpoint.password is not None or endpoint.query or endpoint.fragment:
        raise ValueError(label+' must be an HTTP(S) base URL without userinfo, query or fragment')
    # Accessing .port also rejects invalid textual/out-of-range ports.
    endpoint.port
    return value.rstrip('/')


def request(url,token,body=None):
    headers={'Authorization':'Bearer '+token}
    if body is not None:headers['Content-Type']='application/json'
    with urlopen(Request(url,data=json.dumps(body).encode() if body is not None else None,headers=headers),timeout=180) as response:
        return response.read()


def redaction_patterns(secrets):
    patterns=set()
    for secret in secrets:
        if not secret:continue
        patterns.update(x.encode('utf-8') for x in (secret,html.escape(secret),quote(secret,safe=''),json.dumps(secret,ensure_ascii=True)[1:-1],json.dumps(secret,ensure_ascii=False)[1:-1]))
    return sorted(patterns,key=len,reverse=True)


def redact(data,secrets):
    for pattern in redaction_patterns(secrets):data=data.replace(pattern,b'[REDACTED]')
    return data


def sanitized(value,secrets):
    if isinstance(value,dict):
        return {k:('[REDACTED]' if k.lower() in ('api_key','token','authorization','bench_api_token','model_api_key') else sanitized(v,secrets)) for k,v in value.items()}
    if isinstance(value,list):return [sanitized(v,secrets) for v in value]
    if isinstance(value,str):return redact(value.encode(),secrets).decode()
    return value


def save_bytes(out,name,data,secrets,manifest,saved_override=None):
    saved=redact(data if saved_override is None else saved_override,secrets)
    (out/name).write_bytes(saved)
    manifest[name]={'source_sha256':hashlib.sha256(data).hexdigest(),'source_bytes':len(data),'saved_sha256':hashlib.sha256(saved).hexdigest(),'saved_bytes':len(saved),'redacted':saved!=data}
    (out/'artifacts-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


def save_json(out,name,value,secrets,manifest):
    # Raw source hash describes the JSON response/receipt representation passed
    # here; downloaded artifacts use their exact response bytes in save_bytes.
    data=json.dumps(value,indent=2).encode()
    saved=json.dumps(sanitized(value,secrets),indent=2).encode()
    save_bytes(out,name,data,secrets,manifest,saved_override=saved)


def payload(model_url,continuous=False):
    result={'profile':'prose-v1','url':validate_url(model_url,'Model endpoint'),'model':'deepseek-v4-flash','gpus':4,'concurrency':[64],'seed':42}
    if continuous:result['continuous_usage']=True
    return result


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-url',required=True)
    ap.add_argument('--continuous-usage',action='store_true',help='New accounting run; differs from historical best parameters')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--execute',action='store_true')
    a=ap.parse_args(argv);body=payload(a.model_url,a.continuous_usage)
    if not a.execute:
        print(json.dumps({'execute':False,'submission':body,'expected_profile_sha256':PROFILE_SHA,'expected_runner_sha256':RUNNER_SHA,'expected_asset_sha256':ASSET_SHA,'network_used':False,'gpu_initialized':False},indent=2));return
    if a.out is None:raise ValueError('Use a fresh --out directory')
    base=validate_url(os.environ['BENCH_URL'],'Benchmark endpoint');token=os.environ['BENCH_API_TOKEN'];model_key=os.environ.get('MODEL_API_KEY','');secrets=(token,model_key)
    if not token:raise ValueError('BENCH_API_TOKEN must be nonempty')
    # mkdir rejects a previous receipt before any network request. A failed
    # submission remains inspectable; rerun must use another explicit directory.
    a.out.mkdir(parents=True,exist_ok=False);manifest={}
    profiles_bytes=request(base+'/v1/profiles',token)
    save_bytes(a.out,'profiles.json',profiles_bytes,secrets,manifest)
    profiles=json.loads(profiles_bytes)['profiles'];profile=next(x for x in profiles if x['id']=='prose-v1')
    if profile.get('sha256')!=PROFILE_SHA:raise ValueError('Official profile changed; no job submitted')
    submission={**body,'api_key':model_key}
    # Persist intent BEFORE the only POST. A timeout may mean the service
    # accepted it; this client never retries POST automatically.
    save_json(a.out,'submission-intent.json',{'state':'about_to_submit_once','submitted_at_unix':time.time(),'endpoint':base+'/v1/jobs','request':submission,'retry_policy':'no automatic POST retry; inspect remote jobs after ambiguous failure'},secrets,manifest)
    job_bytes=request(base+'/v1/jobs',token,submission)
    save_bytes(a.out,'submission.json',job_bytes,secrets,manifest);job=json.loads(job_bytes)
    if not isinstance(job.get('id'),str) or not job['id']:raise ValueError('Job ID missing; inspect saved submission without retry')
    url=base+'/v1/jobs/'+quote(job['id'],safe='');deadline=time.monotonic()+7200
    while time.monotonic()<deadline:
        status_bytes=request(url+'?wait_s=30',token)
        save_bytes(a.out,'status.json',status_bytes,secrets,manifest);status=json.loads(status_bytes)
        if status['status'] in ('completed','failed','cancelled','canceled'):break
        time.sleep(1)
    else:raise RuntimeError('Benchmark wait timed out; inspect saved job without resubmitting')
    for name in ARTIFACTS:
        try:data=request(url+'/artifacts/'+name,token)
        except HTTPError as error:
            save_json(a.out,name+'.missing.json',{'artifact':name,'HTTP_status':error.code},secrets,manifest);continue
        save_bytes(a.out,name,data,secrets,manifest)
    result=json.loads((a.out/'result.json').read_text());identity=result['benchmark']
    if identity.get('profile')!='prose-v1' or identity.get('profile_sha256')!=PROFILE_SHA or identity.get('runner_sha256')!=RUNNER_SHA or identity.get('assets_sha256',{}).get('prose/suite.jsonl')!=ASSET_SHA:
        raise ValueError('Returned profile/runner/assets differ; downloaded records preserved, no comparable-score claim')
    accounting=audit_directory(a.out,expected_loads=['concurrency=64'])
    save_json(a.out,'audit.json',accounting,secrets,manifest)
    accepted=status['status']=='completed' and result.get('valid') is True and accounting['accepted']
    print(json.dumps(sanitized({'job':job['id'],'status':status['status'],'valid':result.get('valid'),'accepted':accepted,'directory':str(a.out)},secrets),indent=2))
    if not accepted:
        raise RuntimeError('Benchmark failed, invalid, or failed raw accounting; all downloaded artifacts preserved')


if __name__=='__main__':
    try:main()
    except HTTPError as error:raise SystemExit('Benchmark HTTP '+str(error.code)+'; credentials not echoed; do not blindly resubmit POST')
    except (OSError,ValueError,KeyError,RuntimeError,StopIteration) as error:
        secrets=(os.environ.get('BENCH_API_TOKEN',''),os.environ.get('MODEL_API_KEY',''))
        raise SystemExit(redact(str(error).encode(),secrets).decode()+'; inspect saved intent before any resubmission')
