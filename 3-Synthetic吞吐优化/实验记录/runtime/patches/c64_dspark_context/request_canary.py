from pathlib import Path
import sys,json,time,urllib.request,urllib.error,concurrent.futures,hashlib,datetime
R=Path(__file__).resolve().parents[3];service=sys.argv[1]
BASELINE=R/'results/context-alias-001/mixed-correctness-01'
O=R/'results'/service/'context-canary-01';O.mkdir(exist_ok=False)
def call(path,body=None,rank=None,timeout=240):
 h={'Content-Type':'application/json'}
 if rank is not None:h['X-data-parallel-rank']=str(rank)
 req=urllib.request.Request('http://127.0.0.1:18011'+path,data=None if body is None else json.dumps(body).encode(),headers=h)
 with urllib.request.urlopen(req,timeout=timeout) as f:
  raw=f.read();return json.loads(raw) if raw else {}
def idle():
 with urllib.request.urlopen('http://127.0.0.1:18011/metrics',timeout=10) as f:s=f.read().decode()
 a=[float(l.split()[-1]) for l in s.splitlines() if l.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
 assert len(a)==8 and not any(a),a
 return s
(O/'metrics-before.txt').write_text(idle())
plan=R/'records/mixed-correctness-inputs-20261129.json'
if plan.exists():inputs=json.loads(plan.read_text())
else:
 corpus='\n\n'.join(p.read_text() for p in sorted((R/'scripts').glob('*.py')))
 ids=call('/tokenize',{'model':'deepseek-v4-flash','prompt':corpus,'add_special_tokens':False})['tokens']
 assert len(ids)>25000
 cases=[]
 for case,n,lens,out in [('short',1,[127],64),('heterogeneous',8,[127,1024,4100,8192],128),('c64',64,[4100],128),('short-after',1,[127],64)]:
  cases.append({'case':case,'requests':[{'index':i,'rank':i%4,'prompt_ids':ids[(i*113)%12000:(i*113)%12000+lens[i%len(lens)]],'max_tokens':out} for i in range(n)]})
 inputs={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_sha256':hashlib.sha256(corpus.encode()).hexdigest(),'cases':cases}
 with plan.open('x') as f:json.dump(inputs,f)
assert (BASELINE/'input-sha256.txt').read_text()==hashlib.sha256(plan.read_bytes()).hexdigest(),'Baseline input identity differs'
(O/'input-sha256.txt').write_text(hashlib.sha256(plan.read_bytes()).hexdigest())
before=call('/collective_rpc',{'method':'dspark_context_status','args':[],'kwargs':{}})
(O/'status-before.json').write_text(json.dumps(before))
errors=[];count=0
for case in inputs['cases']:
 name=case['case'];out=O/name;out.mkdir()
 def one(item):
  i=item['index'];body={'model':'deepseek-v4-flash','prompt':item['prompt_ids'],'max_tokens':item['max_tokens'],'temperature':0,'seed':42,'ignore_eos':True,'return_token_ids':True,'cache_salt':'correctness-20261129-'+service+'-'+name+'-'+str(i),'logprobs':3 if len(case['requests'])==1 else None}
  try:
   x=call('/v1/completions',body,item['rank']);ids=x['choices'][0]['token_ids']
   assert len(ids)==item['max_tokens'] and x['usage']['completion_tokens']==len(ids)
   assert x['usage']['prompt_tokens']==len(item['prompt_ids'])
   assert all(type(t) is int and t>=0 for t in ids)
   result={'index':i,'response':x,'output_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
  except Exception as e:
   result={'index':i,'error':type(e).__name__,'message':str(e)}
   if isinstance(e,urllib.error.HTTPError):result['body']=e.read().decode()[:2000]
  (out/(str(i)+'.json')).write_text(json.dumps(result));return result
 with concurrent.futures.ThreadPoolExecutor(len(case['requests'])) as pool:rows=list(pool.map(one,case['requests']))
 failures=[x for x in rows if 'error' in x];errors+=failures;count+=len(rows)
 (out/'metrics-after.txt').write_text(idle())
 print(json.dumps({'case':name,'requests':len(rows),'errors':failures}),flush=True)
 if failures:break
status=call('/collective_rpc',{'method':'dspark_context_status','args':[],'kwargs':{}})
(O/'status-after.json').write_text(json.dumps(status))
def statuses(x):
 if isinstance(x,dict):
  if 'installed' in x and 'counters' in x:yield x
  else:
   for value in x.values():yield from statuses(value)
 elif isinstance(x,list):
  for value in x:yield from statuses(value)
rows=list(statuses(status));assert rows and all(x['installed'] for x in rows),status
# HTTP collective return may expose only DP0. Persist visible per-rank state;
# root independently inspects worker logs/rank evidence for all4rank identity.
active=sum(x['counters'].get('compacted_calls',0) for x in rows)
saved=sum(x['counters'].get('saved_projection_rows',0) for x in rows)
assert active>0 and saved>0,('candidate never activated',rows)
comparisons=[]
for case in inputs['cases']:
 for item in case['requests']:
  name=case['case'];i=item['index'];a=BASELINE/name/(str(i)+'.json');b=O/name/(str(i)+'.json')
  if not a.exists() or not b.exists():continue
  ra=json.loads(a.read_text());rb=json.loads(b.read_text())
  if 'error' in ra or 'error' in rb:continue
  ca=ra['response']['choices'][0];cb=rb['response']['choices'][0]
  ta=ca['token_ids'];tb=cb['token_ids'];first=next((j for j,(x,y) in enumerate(zip(ta,tb)) if x!=y),None)
  if first is None and len(ta)!=len(tb):first=min(len(ta),len(tb))
  comparisons.append(dict(case=name,index=i,token_ids_equal=ta==tb,first_token_difference=first,
   baseline_tokens=len(ta),candidate_tokens=len(tb),baseline_sha256=ra.get('output_sha256'),candidate_sha256=rb.get('output_sha256'),
   logprobs_equal=ca.get('logprobs')==cb.get('logprobs')))
(O/'output-comparison.json').write_text(json.dumps(comparisons,indent=2))
summary={'passed_smoke':not errors,'requests':count,'errors':errors,'formal_benchmark':False,'compacted_calls':active,'saved_projection_rows':saved,'token_output_comparison':{'baseline':str(BASELINE),'compared':len(comparisons),'token_exact_matches':sum(x['token_ids_equal'] for x in comparisons),'token_differences':sum(not x['token_ids_equal'] for x in comparisons)},'draft_ids_qualified':False,'model_quality_established':False,'input_sha256':hashlib.sha256(plan.read_bytes()).hexdigest()}
(O/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if errors:raise SystemExit(2)
