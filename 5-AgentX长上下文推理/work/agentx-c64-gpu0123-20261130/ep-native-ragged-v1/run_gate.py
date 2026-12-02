"""Default-inert bounded original target8 + mixed output8 nativeDBO gate."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
import argparse,importlib.util,json,sys,types,time
from pathlib import Path
from urllib.request import Request,urlopen

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from raggeddbo.contracts import W,RESULTS,PACKAGE,PARENT,verify,sha,require
BASE='http://127.0.0.1:18121'
WORKER='raggeddbo.worker.RaggedDBOWorker'
TARGET_SHA='066cef6c7f479700bbfecf406b759e0335b2064a7910bc6f0e24a352a4d8b55d'


def write(path,value):
    with path.open('x')as f:json.dump(value,f,indent=2,allow_nan=False)
def rpc(method,*args):
    request=Request(BASE+'/collective_rpc',data=json.dumps(dict(method=method,args=args,kwargs={},timeout=120)).encode(),headers={'Content-Type':'application/json'})
    with urlopen(request,timeout=180)as response:return json.load(response)
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def snapshot(directory):
    require(directory.parent==RESULTS and directory.name.startswith('agentx-2000-epdet-'),'Own nativeEP diagnostic generation')
    cfg=json.loads((directory/'effective-config.json').read_text());env=cfg['environment'];argv=cfg['argv']
    require(env['CUDA_VISIBLE_DEVICES']=='0,1,2,3'and env.get('TASK4_NATIVE_DBO')=='1'and '--enable-dbo'in argv and argv[argv.index('--worker-extension-cls')+1]==WORKER,'Exact fresh nativeDBO configuration')
    builder=load('_native_dbo_current_build',PACKAGE/'build_config.py')
    expected=builder.build(directory.name,Path(env['TASK4_STABLE_CUTOFF_GATE']),Path(env['TASK4_STABLE_DECODE_GATE']),Path(env['TASK4_EP_DIAG_FC1_GATE']),Path(env['TASK4_MOE_ADMISSION_RECEIPT']))
    require(cfg==expected,'Exact source/receipt locked nativeDBO config')
    locked=json.loads((directory/'source-manifest.json').read_text())
    for path,want in verify(env['TASK4_NATIVE_RAGGED_SHA256']).items():require(locked.get(path)==want and sha(path)==want,'Launch source lock drift '+path)
    bench=load('_native_dbo_bench_identity',W/'scripts/bench_c64.py')
    require(sha(W/'scripts/bench_c64.py')=='af54bac546eb7c1522b9a2ffb7b9c3f2ae5aa02675388841cd74a63648d37161','Original bench identity required')
    return dict(bench=bench.service_snapshot(directory,live=True),config_sha256=sha(directory/'effective-config.json'),sources=locked)


def statuses(directory,label):
    out=directory/('dbo-status-'+label);require(not out.exists(),'Fresh all4 status directory')
    value=rpc('task4_native_dbo_status',str(out));write(directory/('dbo-status-'+label+'-rpc.json'),value)
    rows=[]
    for rank in range(4):
        p=out/f'rank{rank}.json';row=json.loads(p.read_text());s=row['selectors'];m=row['moe']
        require(row['rank']==rank and row['generation']==directory.name and row['active'],'All4generation/status')
        require(s['qualification_status_ok']and not s['failures']and all(x['error_code']==0 and x['guards']for x in s['modes'].values()),'All4selector sticky errors/guards')
        require(m['active']and not m['failures']and row['fc1']['active']and not row['target_probe']['errors'],'All4MoE/FC1/probe status')
        require(row['ragged']['active']and row['ragged']['generation']==directory.name and row['ragged']['rank']==rank,'All4actual ragged installation')
        rows.append(row)
    require({p.name for p in out.glob('*.json')}=={f'rank{n}.json'for n in range(4)},'Exactall4files')
    return rows


def output_round(directory,selected,label):
    out=directory/('output-native-dbo-'+label);out.mkdir(exist_ok=False);result=[]
    def submit(item):
        row=dict(rank=item['rank'],label=item['label'],ok=False)
        try:
            body=dict(model='deepseek-v4-flash',prompt=item['tokens'],max_tokens=128,temperature=0,seed=42,ignore_eos=True,add_special_tokens=False,stream=False,return_token_ids=True,cache_salt='nativedbo-'+label+'-'+item['label'])
            req=Request(BASE+'/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','X-data-parallel-rank':str(item['rank'])})
            with urlopen(req,timeout=600)as response:value=json.load(response)
            row['result']=value;usage=value['usage'];choice=value['choices'][0]
            require(usage['prompt_tokens']==len(item['tokens'])and usage['completion_tokens']==128 and usage['prompt_tokens_details']['cached_tokens']==0,'Unchanged exact output/zero-cache contract')
            require(choice['finish_reason']=='length'and len(choice['token_ids'])==128,'Full output128 tokens required')
            row['token_ids']=choice['token_ids'];row['ok']=True
        except BaseException as error:row.update(error_type=type(error).__name__,error=str(error))
        return row
    with ThreadPoolExecutor(max_workers=4)as pool:
        for future in as_completed([pool.submit(submit,item)for item in selected]):
            row=future.result();result.append(row)
            with(out/'requests.jsonl').open('a')as f:f.write(json.dumps(row)+'\n')
    require(len(result)==4 and all(r['ok']for r in result),'Bounded mixed output request failed; raw retained')
    return {r['label']:r['token_ids']for r in result}


def run(directory,fixture):
    before=snapshot(directory);summary=dict(passed=False,formal_eligible=False,raw_retained=True,thresholds_relaxed=False)
    write(directory/'native-ragged-controller-start.json',dict(requests=dict(target=8,output=8),fixture=str(fixture),fixture_sha256=sha(fixture)))
    try:
        write(directory/'native-dbo-validation-begin.json',rpc('task4_native_dbo_begin_validation'))
        initial=statuses(directory,'initial')
        raw=(PARENT/'target-parent-source.txt').read_text();require(sha(PARENT/'target-parent-source.txt')==TARGET_SHA,'Exactoriginaltarget source')
        old="extension!='epdiag.worker.DeterministicEPProbeWorker'";new="extension!='raggeddbo.worker.RaggedDBOWorker'"
        require(raw.count(old)==1,'Oneexactworkeranchor');changed=raw.replace(old,new,1);require(changed.replace(new,old,1)==raw,'Exactoneworker adaptation')
        sys.path.insert(0,str(W/'ep-native-deterministic-v2'))
        target=types.ModuleType('_native_dbo_original_target');target.__file__=str(PARENT/'target-parent-source.txt')
        exec(compile(changed,target.__file__,'exec'),target.__dict__)
        selected=target.select(fixture,'mixed')
        for repeat in(1,2):
            stage='nativedbomixed'+str(repeat);target.run(directory,fixture,directory/('target-probe-'+stage),stage,'mixed');statuses(directory,'target'+str(repeat))
        compare=load('_native_dbo_original_compare',PARENT/'target_compare.py');quality=compare.compare(directory/'target-probe-nativedbomixed1',directory/'target-probe-nativedbomixed2');write(directory/'native-dbo-target-compare.json',quality);require(quality['passed'],'Originalfullvocab .03/.999 gate failed')
        a=output_round(directory,selected,'one');middle=statuses(directory,'output1');b=output_round(directory,selected,'two');final=statuses(directory,'output2')
        require(a==b,'Actualfull output tokens differ underDBO')
        experts_before=sum(sum(r['moe']['expert_calls'])for r in initial);experts_after=sum(sum(r['moe']['expert_calls'])for r in final)
        require(experts_after>experts_before,'ActualeagerDBO expert calls must advance')
        require(sum(sum(r['moe']['calls'])for r in final)>sum(sum(r['moe']['calls'])for r in initial),'ActualmovedMoE lanes must execute')
        activation=[]
        for rank in range(4):
            ra=initial[rank]['ragged']['counters'];rb=final[rank]['ragged']['counters']
            require(rb.get('prepared_ragged_steps',0)>ra.get('prepared_ragged_steps',0),'Actual all4 ragged real-request preparation must advance')
            require(final[rank]['moe']['frontend']['capped_calls']>initial[rank]['moe']['frontend']['capped_calls'],'All4 actual capped model calls must advance')
            for lane in range(2):
                dm=final[rank]['moe']['calls'][lane]-initial[rank]['moe']['calls'][lane]
                de=final[rank]['moe']['expert_calls'][lane]-initial[rank]['moe']['expert_calls'][lane]
                require(dm>0 and de>0,'All4 bothlane actual MoE activation')
                activation.append(dict(rank=rank,lane=lane,moved_delta=dm,expert_delta=de))
        require(snapshot(directory)==before,'Identity/source changed')
        summary.update(passed=True,complete=True,requests=dict(target=8,output=8),selected_fullvocab_repeat=quality['passed'],full_output128_repeat_exact=True,all4_status=True,actual_expert_calls=experts_after-experts_before,
            actual_all4_bothlane_counters=activation,actual_ragged_preparation=True,numerical_limits=dict(relative_l2_max=.03,cosine_min=.999),long_output1024_qualified=False,prefix_qualified=False,formal_qualified=False)
        write(directory/'native-ragged-controller-complete.json',summary);print(json.dumps(summary),flush=True)
    except BaseException as error:
        summary.update(error_type=type(error).__name__,error=str(error));write(directory/'native-ragged-controller-failure.json',summary);raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--service-dir',type=Path);p.add_argument('--fixture',type=Path,default=W/'configs/k6-quality-prompts-20261130T1014.json');a=p.parse_args()
    if not a.run:print(json.dumps(dict(run=False,GPU_used=False,network=False,requests=dict(target=8,output=8),formal_eligible=False)))
    else:
        require(a.service_dir is not None,'Explicitreadyownedgeneration');run(a.service_dir.resolve(),a.fixture.resolve())
