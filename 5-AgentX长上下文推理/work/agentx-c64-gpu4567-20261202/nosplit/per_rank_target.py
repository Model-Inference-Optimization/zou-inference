from pathlib import Path
import sys,json
T=Path('/home/zoujiarui/aiinfra/task4');N=T/'work/agentx-c64-gpu4567-20261202/nosplit';R=T/'results/agentx-2000-nosplit4567-20261202-01';sys.path.insert(0,str(N/'quality'));import run_quality as q
out=R/'per-rank-target';out.mkdir(exist_ok=False);target=q.original_target();item=next(c for c in json.loads(q.FIXTURE.read_text())['cases']if c['id']=='code65536');compare=q.load('_prcompare',q.W/'ep-native-dbo-v5/target_compare.py');refrows,_=compare.rows(q.ORACLE/'target-probe-decodequalmixed1');oracle=next(v for k,v in refrows.items()if json.loads(k)['label']=='code65536');balanced,_=compare.rows(R/'target-probe-balcross1');checks=[]
for rank in range(4):
 selected=[dict(rank=rank,label='singlecode65536rank'+str(rank),tokens=item['prompt'])];target.run.__globals__['select']=lambda fixture,cohort:selected
 stage='prsingle'+str(rank);path=R/('target-probe-'+stage);target.run(R,q.FIXTURE,path,stage,'mixed');rows,_=compare.rows(path);meta,values=next(iter(rows.values()));bmeta,bvalues=next(v for k,v in balanced.items()if json.loads(k)['rank']==rank)
 check=dict(rank=rank,vs_oracle=compare.metric(oracle[1],values),vs_balanced_same_rank=compare.metric(values,bvalues),sha256=meta['sha256']);checks.append(check);print(json.dumps(check),flush=True)
(out/'summary.json').write_text(json.dumps(checks,indent=2))
