from pathlib import Path
import json,concurrent.futures,urllib.request,time,traceback
T=Path('/home/zoujiarui/aiinfra/task4');R=T/'results/agentx-2000-native4567-20261202-01';out=R/'primer-tail-profile';fixture=json.loads((T/'work/agentx-c64-gpu0123-20261130/configs/k6-quality-prompts-20261130T1014.json').read_text());case=next(c for c in fixture['cases']if c['id']=='prose131072')
def submit(rank):
 body=dict(model='deepseek-v4-flash',prompt=case['prompt'],max_tokens=128,temperature=0,seed=42,ignore_eos=True,add_special_tokens=False,stream=False,return_token_ids=True,cache_salt='native4567-profile4-'+str(rank));start=time.time();row=dict(rank=rank,start=start,ok=False)
 try:
  req=urllib.request.Request('http://127.0.0.1:18131/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','X-data-parallel-rank':str(rank)})
  with urllib.request.urlopen(req,timeout=600)as r:row['result']=json.load(r)
  row['ok']=row['result']['usage']['completion_tokens']==128
 except Exception as e:row['error']=str(e)
 row['elapsed']=time.time()-start;return row
with concurrent.futures.ThreadPoolExecutor(max_workers=4)as pool:rows=list(pool.map(submit,range(4)))
(out/'requests.json').write_text(json.dumps(rows,indent=2));print(json.dumps([dict(rank=x['rank'],ok=x['ok'],elapsed=x['elapsed'])for x in rows]))
