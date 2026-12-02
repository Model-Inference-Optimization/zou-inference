from pathlib import Path
import sys,json,time,urllib.request,urllib.error,concurrent.futures,hashlib,datetime
R=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127');service=sys.argv[1]
O=R/'results'/service/'short-context-canary-001';O.mkdir(exist_ok=False)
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
plan=R/'records/short-context-canary-inputs-001.json'
if plan.exists():inputs=json.loads(plan.read_text())
else:
 corpus='\n\n'.join(p.read_text() for p in sorted((R/'scripts').glob('*.py')))
 ids=call('/tokenize',{'model':'deepseek-v4-flash','prompt':corpus,'add_special_tokens':False})['tokens']
 assert len(ids)>25000
 cases=[]
 for case,n,lens,out in [('short',1,[127],64),('heterogeneous',8,[127,1024,4100,6144],128),('c64',64,[4100],1024),('short-after',1,[127],64)]:
  cases.append({'case':case,'requests':[{'index':i,'rank':i%4,'prompt_ids':ids[(i*113)%12000:(i*113)%12000+lens[i%len(lens)]],'max_tokens':out} for i in range(n)]})
 inputs={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_sha256':hashlib.sha256(corpus.encode()).hexdigest(),'cases':cases}
 with plan.open('x') as f:json.dump(inputs,f)
(O/'input-sha256.txt').write_text(hashlib.sha256(plan.read_bytes()).hexdigest())
(O/'status-before.json').write_text(json.dumps(call('/collective_rpc',{'method':'task3_execution_pipeline_status','args':[],'kwargs':{}})))
errors=[];count=0
for case in inputs['cases']:
 name=case['case'];out=O/name;out.mkdir()
 def one(item):
  i=item['index'];body={'model':'deepseek-v4-flash','prompt':item['prompt_ids'],'max_tokens':item['max_tokens'],'temperature':0,'seed':42,'ignore_eos':True,'return_token_ids':True,'cache_salt':'correctness-20261129-'+service+'-'+name+'-'+str(i),'logprobs':3 if len(case['requests'])==1 else None}
  try:
   x=call('/v1/completions',body,item['rank']);ids=x['choices'][0]['token_ids']
   assert len(ids)==item['max_tokens'] and x['usage']['completion_tokens']==len(ids)
   assert x['usage']['prompt_tokens']==len(item['prompt_ids'])
   assert x['usage']['prompt_tokens_details']['cached_tokens']==0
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
status=call('/collective_rpc',{'method':'task3_execution_pipeline_status','args':[],'kwargs':{}})
(O/'status-after.json').write_text(json.dumps(status))
summary={'passed_smoke':not errors,'numerical_equivalence_established':False,'service_capacity_only_candidate':True,'requests':count,'errors':errors,'formal_benchmark':False,'input_sha256':hashlib.sha256(plan.read_bytes()).hexdigest()}
(O/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if errors:raise SystemExit(2)
