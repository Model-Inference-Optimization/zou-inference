"""Root-only bounded original target repeats with required per-rank status."""
from hashlib import sha256
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import types
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contracts import W,RESULTS,PARENT,PACKAGE,verify_sources,digest,require

RUNNER_SHA='066cef6c7f479700bbfecf406b759e0335b2064a7910bc6f0e24a352a4d8b55d'
OLD="extension!='epdiag.worker.DeterministicEPProbeWorker'"
NEW="extension!='stablesel.worker.StableCutoffWorker'"


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def write(p,v):
    with p.open('x')as f:json.dump(v,f,indent=2)


def statuses(runner,d,label):
    out=d/('stable-status-'+label)
    require(not out.exists(),'Fresh status output only')
    response=runner.rpc('task4_stable_cutoff_status',str(out))
    rows=[]
    for rank in range(4):
        s=json.loads((out/('rank'+str(rank)+'.json')).read_text())
        require(s['rank']==rank and s['generation']==d.name and s['validation_started']and s['qualification_status_ok']and s['error_code']==0 and s['scratch_guards']and not s['python_failures'],'Actual per-rank stable repair error/epoch invalid')
        rows.append(s)
    require({p.name for p in out.glob('*.json')}=={'rank'+str(i)+'.json'for i in range(4)},'Exact4rankstatusfiles')
    return rows


def run(d,fixture):
    require(d.parent==RESULTS and d.name.startswith('agentx-2000-epdet-stable-'),'Exact new stable diagnostic generation')
    verify_sources()
    cfg=json.loads((d/'effective-config.json').read_text());e=cfg['environment']
    from build_config import build
    require(build(d.name,Path(e['TASK4_STABLE_CUTOFF_GATE']))==cfg,'Exact stable builder/receipt configuration')
    source=json.loads((d/'source-manifest.json').read_text())
    own={str(PACKAGE/'manifest.json'):digest(PACKAGE/'manifest.json')}|{str(PACKAGE/n):h for n,h in json.loads((PACKAGE/'manifest.json').read_text())['files'].items()}
    for n,h in(verify_sources()|own).items():require(source.get(n)==h,'Actual launchsource lock differs '+n)
    sys.path.insert(0,str(PARENT));raw=(PARENT/'run_gate.py').read_text()
    require(sha256(raw.encode()).hexdigest()==RUNNER_SHA and raw.count(OLD)==1,'Exact original targetrunner literal adaptation')
    adapted=raw.replace(OLD,NEW,1);require(adapted.replace(NEW,OLD,1)==raw,'One extension literal only')
    runner=types.ModuleType('_stable_original_target_runner');runner.__file__=str(PARENT/'run_gate.py');exec(compile(adapted,runner.__file__,'exec'),runner.__dict__)
    compare=load('_stable_original_target_compare',PARENT/'compare.py')
    require(fixture.parent==W/'configs'and fixture.exists(),'Exact existing fixed fixture')
    before=runner.rpc('task4_stable_cutoff_begin_validation')
    write(d/'stable-validation-begin.json',before)
    summaries=[]
    try:
        for repeat in[1,2]:
            stage='stablemixed'+str(repeat);pre=statuses(runner,d,stage+'pre')
            runner.run(d,fixture,d/('target-probe-'+stage),stage,'mixed')
            post=statuses(runner,d,stage+'post')
            require(sum(s['calls']for s in post)>sum(s['calls']for s in pre),'Actual stable prefill calls must advance')
        result=compare.compare(d/'target-probe-stablemixed1',d/'target-probe-stablemixed2')
        write(d/'stable-target-selfcompare.json',result)
        summary=dict(complete=True,passed=result['passed'],thresholds_relaxed=False,formal_eligible=False,full_model_quality_qualified=False,
                     checks=[dict(label=r['key']['label'],rank=r['key']['rank'],relative_l2=r['relative_l2'],cosine=r['cosine'],passed=r['passed'])for r in result['checks']])
        write(d/'stable-target-controller-complete.json',summary);print(json.dumps(summary),flush=True)
    except BaseException as error:
        write(d/'stable-target-controller-failure.json',dict(type=type(error).__name__,error=str(error),raw_retained=True,formal_eligible=False,full_model_quality_qualified=False));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--service-dir',type=Path);p.add_argument('--fixture',type=Path,default=W/'configs/k6-quality-prompts-20261130T1014.json');a=p.parse_args()
    if not a.run:print(json.dumps(dict(run=False,network=False,GPU_used=False,requests=8,mixed_repeats=2,prompt_lengths=[128,4097,65536,257],required_prepost_status_all4ranks=True,formal_submission=False)))
    else:
        if a.service_dir is None:raise ValueError('Explicit ready own service')
        run(a.service_dir.resolve(),a.fixture.resolve())
