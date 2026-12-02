from pathlib import Path
import sys,json,hashlib,importlib.util,traceback
from urllib.request import urlopen,Request
T=Path('/home/zoujiarui/aiinfra/task4');W=T/'work/agentx-c64-gpu4567-20261202/nosplit';R=T/'results/agentx-2000-nosplit4567-20261202-01';out=R/'balanced-target-crossreference';out.mkdir(exist_ok=False)
sys.path.insert(0,str(W/'quality'));import run_quality as q
before=q.identity.snapshot(R,live=True)
with urlopen(Request(q.BASE+'/stop_profile',data=b'{}',headers={'Content-Type':'application/json'}),timeout=120)as r:pass
target=q.original_target();fixture=q.FIXTURE;cases=json.loads(fixture.read_text())['cases'];item=next(c for c in cases if c['id']=='code65536');selected=[dict(rank=r,label='balancedcode65536rank'+str(r),tokens=item['prompt'])for r in range(4)]
target.run.__globals__['select']=lambda fixture,cohort:selected
compare=q.load('_balcompare',q.W/'ep-native-dbo-v5/target_compare.py');refrows,_=compare.rows(q.ORACLE/'target-probe-decodequalmixed1');ref=next(v for k,v in refrows.items()if json.loads(k)['label']=='code65536')
summary=dict(passed=False,formal_score=False,full_model_quality=False)
try:
 initial=q.statuses(R,'balcrossinitial');checks=[]
 for repeat in (1,2):
  stage='balcross'+str(repeat);path=R/('target-probe-'+stage);target.run(R,fixture,path,stage,'mixed');rows,_=compare.rows(path)
  for key,(meta,values)in rows.items():
   m=compare.metric(ref[1],values);checks.append(dict(repeat=repeat,key=json.loads(key),byte_exact=ref[0]['sha256']==meta['sha256'],**m,passed=m['relative_l2']<=.03 and m['cosine']>=.999))
 final=q.statuses(R,'balcrossfinal');counts=[dict(rank=r,lane=l,calls=final[r]['moe']['calls'][l]-initial[r]['moe']['calls'][l],experts=final[r]['moe']['expert_calls'][l]-initial[r]['moe']['expert_calls'][l])for r in range(4)for l in range(2)]
 summary.update(passed=all(x['passed']for x in checks),checks=checks,counters=counts,actual_no_split_all4=all(x['calls']==0 and x['experts']==0 for x in counts),reference=str(q.ORACLE/'target-probe-decodequalmixed1'),same_code_prefix_hash=q.token_hash(item['prompt']),source_sha256=q.sha(__file__))
except Exception as e:summary.update(error=str(e),traceback=traceback.format_exc())
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
