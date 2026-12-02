"""Later explicit TARGET stage runner; default is a CPU-only plan."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from urllib.request import Request,urlopen

ROOT=Path(__file__).resolve().parent
T=Path('/home/zoujiarui/aiinfra/task4');W=T/'work/agentx-c64-gpu0123-20261130'
BASE='http://127.0.0.1:18121'
BENCH=W/'scripts/bench_c64.py';BENCH_SHA='af54bac546eb7c1522b9a2ffb7b9c3f2ae5aa02675388841cd74a63648d37161'
sys.path.insert(0,str(ROOT))
from epdiag.target_probe import token_hash


def fetch(path,body):
    with urlopen(Request(BASE+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'}),timeout=600)as r:return json.load(r)


def rpc(method,*args):return fetch('/collective_rpc',dict(method=method,args=args,kwargs={},timeout=120))


def select(fixture,cohort):
    data=json.loads(fixture.read_text())
    if data.get('model')!='deepseek-v4-flash' or data.get('schema')!=1:raise RuntimeError('Exact0731 outputgate fixture schema required')
    cases=data['cases'];wanted=[('code-short',128),('code4097',4097),('code65536',65536),('prose-short',257)]
    selected=[]
    for rank,(label,n)in enumerate(wanted):
        rows=[c for c in cases if c['id']==label]
        if len(rows)!=1:raise RuntimeError('Exactfixture case multiplicity')
        row=rows[0]
        if len(row['prompt'])!=n or token_hash(row['prompt'])!=row['prompt_sha256']:raise RuntimeError('Promptfixturelength/hash drift')
        selected.append(dict(label=label,tokens=row['prompt'],rank=rank))
    if cohort=='single':selected=selected[:1]
    elif cohort!='mixed':raise ValueError('single or mixed required')
    return selected


def expected_keys(selected):return [dict(label=p['label'],rank=p['rank'],prefix_sha256=token_hash(p['tokens']),position=len(p['tokens'])-1,query_token=p['tokens'][-1])for p in selected]


def run(d,fixture,out,stage,cohort):
    if sha256(BENCH.read_bytes()).hexdigest()!=BENCH_SHA:raise RuntimeError('Existingbenchlocksource drift')
    spec=importlib.util.spec_from_file_location('_target_teacherforce_lock',BENCH);bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)
    before=bench.service_snapshot(d,live=True)
    cfg=json.loads((d/'effective-config.json').read_text());argv=cfg['argv'];env=cfg['environment'];k=5
    extension=argv[argv.index('--worker-extension-cls')+1]
    if extension!='epdiag.worker.DeterministicEPProbeWorker'or env.get('TASK4_EP_DIAG')!='1'or env.get('TASK4_TARGET_PROBE')!='1':raise RuntimeError('Only fresh EPdet targetprobe service allowed')
    speculation=json.loads(argv[argv.index('--speculative-config')+1])
    if speculation.get('method')!='dspark'or speculation.get('num_speculative_tokens')!=k:raise RuntimeError('Speculation config/env mismatch')
    for p in d.glob('agentx-c64-*/terminal-or-latest-status.json'):
        if json.loads(p.read_text())['status']not in('completed','failed','cancelled','canceled'):raise RuntimeError('Ownformalactive')
    text=(d/'service.log').read_text();markers=[json.loads(line.split('[epdiag-deterministic] ',1)[1])for line in text.splitlines()if '[epdiag-deterministic] 'in line]
    if len(markers)!=4 or {r['rank']for r in markers}!=set(range(4))or any(not r['active']or r['generation']!=d.name or not r['deterministic_output']or r['legacy_dispatch']or r['formal_eligible']for r in markers):raise RuntimeError('Exactfourrank EPdet activation required')
    actual=rpc('epdiag_status')['results']
    if len(actual)!=1 or not actual[0]['integration']['active']or actual[0]['formal_eligible']or actual[0]['target_probe']['armed']:raise RuntimeError('ActualEPdet provider/plan evidence failed')
    with(d/('epdet-plans-'+stage+'.json')).open('x')as f:json.dump(actual,f,indent=2)
    selected=select(fixture,cohort);requests=[];receipt=None;disarm=None;failure=None
    def submit(p):
        row=dict(label=p['label'],rank=p['rank'],ok=False)
        try:
            body=dict(model='deepseek-v4-flash',prompt=p['tokens'],max_tokens=1,temperature=0,seed=42,ignore_eos=True,
                add_special_tokens=False,stream=False,return_token_ids=True,cache_salt='targetprobe-'+stage+'-'+p['label'])
            request=Request(BASE+'/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','X-data-parallel-rank':str(p['rank'])})
            with urlopen(request,timeout=600)as r:result=json.load(r)
            row['result']=result
            if result['usage']['prompt_tokens']!=len(p['tokens'])or result['usage']['completion_tokens']!=1 or result['usage']['prompt_tokens_details']['cached_tokens']!=0:raise RuntimeError('Forcedprompt/zero-cache contract mismatch')
            if len(result['choices'])!=1 or result['choices'][0]['finish_reason']!='length'or len(result['choices'][0].get('token_ids',[]))!=1:raise RuntimeError('Exactone output token required')
            row['ok']=True
        except Exception as error:row.update(error_type=type(error).__name__,error=str(error))
        return row
    try:
        receipt=rpc('task4_target_probe_arm',stage,str(out),selected)
        with ThreadPoolExecutor(max_workers=len(selected))as pool:
            futures=[pool.submit(submit,p)for p in selected]
            for future in as_completed(futures):
                row=future.result();requests.append(row)
                with(out/'requests.jsonl').open('a')as f:f.write(json.dumps(row)+'\n')
    except Exception as error:failure=dict(type=type(error).__name__,error=str(error))
    finally:
        try:disarm=rpc('task4_target_probe_disarm')
        except Exception as error:failure=dict(type=type(error).__name__,error='disarm: '+str(error),prior=failure)
    if not out.is_dir():raise RuntimeError('NoRPCcaptureoutput; arm/disarm error='+str(failure))
    status_paths=[];errors=[]
    expected=expected_keys(selected)
    for rank in range(4):
        p=out/('rank'+str(rank)+'-'+stage+'-status.json');status_paths.append(p.name)
        try:
            state=json.loads(p.read_text());expected_count=sum(x['rank']==rank for x in selected)
            if state['errors']or state['armed']or state['records']!=expected_count or len(state['records_metadata'])!=expected_count or state['generation']!=d.name or state['rank']!=rank or state['stage']!=stage:raise RuntimeError('Exactrank/stage multiplicity differs')
        except Exception as error:errors.append(dict(rank=rank,type=type(error).__name__,error=str(error)))
    try:after=bench.service_snapshot(d,live=True)
    except Exception as error:after=None;errors.append(dict(type=type(error).__name__,error='afterlock: '+str(error)))
    complete=failure is None and not errors and len(requests)==len(selected)and all(r['ok']for r in requests)and before==after
    evidence=dict(schema=1,complete=complete,before=before,after=after,arm=receipt,disarm=disarm,requests=requests,
        failure=failure,errors=errors,status_files=status_paths,generation=d.name,K=k,cohort=cohort,
        fixture_sha256=sha256(fixture.read_bytes()).hexdigest(),stage=stage,expected_keys=expected,selected_targetrows=len(selected),
        draft_logits_qualified=False,all_verification_rows_qualified=False,full_model_quality_qualified=False,
        graph_mode_observed=False,zero_query_observed=False,eager_config='--enforce-eager'in argv)
    with(out/'run-receipt.json').open('x')as f:json.dump(evidence,f,indent=2)
    if not complete:raise RuntimeError('Targetstage failed; raw evidence retained '+str(out))
    print(json.dumps(dict(stage=stage,cohort=cohort,targetrows=len(selected),directory=str(out),numerical_comparison_pending=True,full_model_quality_qualified=False)))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');ap.add_argument('--service-dir',type=Path);ap.add_argument('--fixture',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--stage');ap.add_argument('--cohort',choices=['single','mixed','both'],default='both');a=ap.parse_args()
    if not a.run:print(json.dumps(dict(run=False,network=False,GPU_used=False,cohorts=['single','mixed'],scope='1 then 4 selectedteacherforced targetrows; separateK5self/K6self/crossK comparisons; nodraftlogitcomparison')));return
    if any(x is None for x in(a.service_dir,a.fixture,a.output,a.stage)):raise ValueError('Explicitservicefixtureoutputstage required')
    d=a.service_dir.resolve();out=a.output.resolve()
    if d.parent!=T/'results'or out.parent!=d or out.exists()or not out.name.startswith('target-probe-'):raise ValueError('Ownfreshstageoutdir required')
    if not a.stage.isalnum()or len(a.stage)>38:raise ValueError('Boundedstage nonce')
    if a.cohort=='both':
        for cohort,suffix in [('single','s'),('mixed','m')]:
            path=out.with_name(out.name+'-'+cohort)
            if path.exists():raise RuntimeError('Never overwrite existingcohort')
            run(d,a.fixture.resolve(),path,a.stage+suffix,cohort)
    else:run(d,a.fixture.resolve(),out,a.stage,a.cohort)


if __name__=='__main__':main()
