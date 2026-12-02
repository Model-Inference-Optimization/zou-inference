from pathlib import Path
import concurrent.futures,json,sys,time,urllib.request,uuid
T=Path('/home/zoujiarui/aiinfra/task4');N=T/'work/agentx-c64-gpu4567-20261202/nosplit';R=T/'results/agentx-2000-nosplit4567-20261202-01';sys.path.insert(0,str(N/'quality'));import run_quality as q
D=R/'long-output1024';D.mkdir(exist_ok=False);before=q.identity.snapshot(R,live=True);fixture=json.loads(q.FIXTURE.read_text());selected=[(r,next(c for c in fixture['cases']if c['id']==name))for r,name in enumerate(['code4097','prose4100','code65536','prose131072'])]
def request(pair,salt):
 rank,c=pair;row=dict(rank=rank,label=c['id'],prompt_sha256=c['prompt_sha256'],ok=False);body=dict(model='deepseek-v4-flash',prompt=c['prompt'],max_tokens=1024,temperature=0,seed=42,ignore_eos=True,add_special_tokens=False,stream=False,return_token_ids=True,cache_salt=salt+'-'+c['id']);start=time.time()
 try:
  req=urllib.request.Request(q.BASE+'/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','X-data-parallel-rank':str(rank)})
  with urllib.request.urlopen(req,timeout=600)as r:row['result']=json.load(r)
  v=row['result'];row['output_ids']=v['choices'][0]['token_ids'];row['ok']=v['usage']['prompt_tokens']==len(c['prompt'])and v['usage']['completion_tokens']==1024 and v['usage']['prompt_tokens_details']['cached_tokens']==0 and len(row['output_ids'])==1024 and v['choices'][0]['finish_reason']=='length'
 except Exception as e:row['error']=str(e)
 row['elapsed_s']=time.time()-start;return row
serial=[]
for pair in selected:
 row=request(pair,'nosplitserial-'+uuid.uuid4().hex);serial.append(row)
 with(D/'serial.jsonl').open('a')as f:f.write(json.dumps(row)+'\n')
 print(json.dumps({k:v for k,v in row.items()if k not in ('result','output_ids')}),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4)as pool:parallel=list(pool.map(lambda p:request(p,'nosplitparallel-'+uuid.uuid4().hex),selected))
with(D/'requests.jsonl').open('x')as f:
 for row in parallel:f.write(json.dumps(row)+'\n')
checks=[dict(rank=a['rank'],label=a['label'],ok=a['ok']and b['ok'],full1024_equal=a.get('output_ids')==b.get('output_ids'))for a,b in zip(serial,parallel)]
summary=dict(passed=all(x['ok']and x['full1024_equal']for x in checks),checks=checks,independent_serial_vs_parallel=True,current_identity=before,formal_score=False,full_model_quality=False);assert q.identity.snapshot(R,live=True)==before;(D/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
