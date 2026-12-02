"""Root-run SGLang native canary; this preparation never runs it."""
from pathlib import Path
import argparse,concurrent.futures,datetime,hashlib,json,math,threading,time,urllib.request,urllib.error
P=argparse.ArgumentParser();P.add_argument('--output',required=True);P.add_argument('--base-url',default='http://127.0.0.1:18011');A=P.parse_args()
if A.base_url!='http://127.0.0.1:18011':raise RuntimeError('Only isolated owned endpoint allowed')
O=Path(A.output).resolve();W=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
if not O.is_relative_to(W/'results'):raise RuntimeError('Results must stay in work results')
O.mkdir(exist_ok=False)
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def call(path,body=None,timeout=300):
 req=urllib.request.Request(A.base_url+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout) as f:return json.load(f)
def idle(label):
 for attempt in range(20):
  x=call('/v1/loads?include=core',timeout=10);save(O/(label+'-loads-'+str(attempt)+'.json'),x)
  ls=x['loads'];assert len(ls)==1,x
  assert all(0<=time.time()-q['timestamp']<30 for q in ls),'Stale native scheduler load snapshot'
  if all(q['num_running_reqs']==0 and q['num_waiting_reqs']==0 for q in ls):return
  time.sleep(1)
 raise RuntimeError('Native scheduler did not drain')
save(O/'model-info.json',call('/model_info',timeout=10))
save(O/'server-info-before.json',call('/server_info',timeout=10))
idle('before')
from transformers import AutoTokenizer
T=AutoTokenizer.from_pretrained('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731',local_files_only=True,trust_remote_code=False)
def prompt_ids(n,i):
 text=('Write correct Python code and unit tests for problem '+str(i)+'. Explain data structures and complexity.\n')
 text+=('An inventory contains integer keys, dependency edges, item counts, priority values and timestamps. Develop an algorithm to process updates, detect cycles, and maintain a deterministic sorted order. Include empty input, duplicate keys and invalid references.\n')*1000
 ids=T.encode(text,add_special_tokens=False)[:n]
 assert len(ids)==n
 return ids
summary=[]
for name,n,outputs in [('one128',1,128),('mixed8',8,128),('c64-512',64,512),('one1024',1,1024)]:
 d=O/name;d.mkdir();idle(name+'-before');barrier=threading.Barrier(n)
 def one(i):
  ilen=[24,513,2048,4100][i%4] if name=='mixed8' else 4100
  inp=prompt_ids(ilen,i)
  body={'input_ids':inp,'sampling_params':{'temperature':0,'max_new_tokens':outputs,'ignore_eos':True,'sampling_seed':42+i},'stream':False,'return_logprob':n==1,'logprob_start_len':-1,'return_text_in_logprobs':False}
  save(d/(str(i)+'-request.json'),body)
  try:
   barrier.wait(timeout=30);start=time.monotonic();x=call('/generate',body)
   save(d/(str(i)+'-response.json'),x)
   ids=x['output_ids'];m=x['meta_info']
   assert len(ids)==outputs and m['completion_tokens']==outputs,(len(ids),m)
   assert m['prompt_tokens']==ilen,m
   assert m['cached_tokens']==0,m
   assert all(type(t) is int and 0<=t<len(T) for t in ids)
   if n==1:
    lp=m['output_token_logprobs'];assert len(lp)==outputs,len(lp)
    assert all(t[0] is not None and math.isfinite(t[0]) for t in lp)
   return {'index':i,'ok':True,'input_tokens':ilen,'output_tokens':outputs,'elapsed':time.monotonic()-start,'sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest(),'unique_ids':len(set(ids))}
  except Exception as e:
   row={'index':i,'ok':False,'error':repr(e)}
   if isinstance(e,urllib.error.HTTPError):row['http_body']=e.read().decode(errors='replace')[:5000]
   save(d/(str(i)+'-failure.json'),row);return row
 start=time.monotonic()
 with concurrent.futures.ThreadPoolExecutor(n) as pool:rs=list(pool.map(one,range(n)))
 row={'case':name,'concurrency':n,'elapsed':time.monotonic()-start,'results':rs,'all_ok':all(x['ok'] for x in rs)};summary.append(row);save(d/'summary.json',row)
 idle(name+'-after');save(O/'summary.json',summary)
 if not row['all_ok']:raise RuntimeError('Canary failed: '+name)
save(O/'server-info-after.json',call('/server_info',timeout=10))
print(json.dumps({'ok':True,'cases':len(summary),'requests':sum(x['concurrency'] for x in summary),'output':str(O),'note':'Native structural/logprob smoke only; not an official score or full numeric equivalence proof'}))
