from pathlib import Path
import os,sys,time,json,subprocess,urllib.request,importlib.util,hashlib,re,signal,argparse
P=Path('/home/zoujiarui/aiinfra/task7')
W=P/'work/prose-c64-20261202'; OLD=P/'work/prose-c64-20261130'; BASE=P/'results/prose-c64-20261202'
KEY=(P/'runtime/bench-model-key').read_text().strip()
HEAD={'Authorization':'Bearer '+KEY}
def save(path,value):
 path=Path(path);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def request(route,body=None,timeout=20):
 headers=dict(HEAD)
 if body is not None:headers['Content-Type']='application/json'
 req=urllib.request.Request('http://127.0.0.1:18007'+route,data=None if body is None else json.dumps(body).encode(),headers=headers)
 with urllib.request.urlopen(req,timeout=timeout) as resp:return resp.read()
def load_bench():
 spec=importlib.util.spec_from_file_location('bench_remote',P/'scripts/bench_remote.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b);return b
def idle():
 text=request('/metrics').decode();values={}
 for line in text.splitlines():
  if line.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{')):
   key=line.split('{')[0];values[key]=values.get(key,0)+float(line.rsplit(' ',1)[1])
 return len(values)==2 and all(v==0 for v in values.values())
def wait_idle():
 for _ in range(60):
  if idle():return
  time.sleep(2)
 raise RuntimeError('service not idle')
def official(r, fresh_process=False):
 b=load_bench();token,bench,url=b.load_settings(None)
 profile=next(x for x in b.get_json(bench+'/v1/profiles',token)['profiles'] if x['id']=='prose-v1')
 assert profile['sha256']=='6f0866116544c8504fb9d3ade43a29854172a2a21af660d24b0c70212b363af0'
 wait_idle()
 try:
  reset=request('/reset_prefix_cache',{})
  assert json.loads(reset)['success'], 'cache reset returned false'
  (r/'cache-reset.txt').write_bytes(reset)
 except urllib.error.HTTPError as error:
  if error.code != 404 or not fresh_process or (r/'official').exists():raise
  save(r/'cache-isolation.json',{'kind':'fresh-service-before-first-formal-load','reset_route_enabled':False,'prior_requests':'four non-overlapping short golden prompts only','service_pid':int((W/'service.pid').read_text())})
 (r/'metrics-before.txt').write_bytes(request('/metrics'))
 rc=subprocess.call([sys.executable,str(P/'scripts/bench_remote.py'),'--profiles','prose-v1','--concurrency','64','--seed','42','--out',str(r/'official')],cwd=P)
 (r/'metrics-after.txt').write_bytes(request('/metrics'))
 save(r/'bench-exit.json',{'returncode':rc,'finished':time.time()})
 if rc:raise RuntimeError('bench failed; evidence retained')
 d=json.loads((r/'official/prose-v1/result.json').read_text());pt=d['points'][0]
 assert d['benchmark']['runner_sha256']=='6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392'
 assert d['benchmark']['assets_sha256']['prose/suite.jsonl']=='51a9a7fbc18ce21a79ac0bf197ca5a268ef7811f354fbb3979355ade28b33f6c'
 summary={'run':r.name,'valid':d['valid'],'window_tps':pt['agg'].get('output_tps_window'),'complete_tps':pt['agg'].get('output_tps'),'ok':pt['requests_ok'],'err':pt['requests_err'],'agg':pt['agg']}
 save(r/'summary.json',summary);print(json.dumps(summary),flush=True)
 return summary
def golden(r):
 reference=json.loads((P/'results/prose-c64-20261130/baseline-r1/golden.json').read_text());samples=[]
 for x in reference:
  actual=json.loads(request('/v1/chat/completions',x['request'],120))
  samples.append({'request':x['request'],'response':actual,'exact_content':actual['choices'][0]['message'].get('content')==x['response']['choices'][0]['message'].get('content')})
 save(r/'golden.json',samples);print('golden exact',sum(x['exact_content'] for x in samples),'/',len(samples),flush=True)
def start(name,budget,extra_args=(),env_overrides=None,qualify_only=False,initial_settings=None):
 r=BASE/name;r.mkdir(exist_ok=False)
 vals=subprocess.check_output(['nvidia-smi','-i','0,1,2,3','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
 if not all(int(v)<1000 for v in vals.splitlines()):raise RuntimeError('GPU0-3 occupied')
 spec=importlib.util.spec_from_file_location('pinned',OLD/'tp4-ep/tp4_ep_bootstrap.py');pinned=importlib.util.module_from_spec(spec);spec.loader.exec_module(pinned);pinned.validate_sources()
 control=W/'scheduler.json';save(control,initial_settings or {'interval':1,'token_budget':budget,'long_prefill_threshold':0,'cache_window':0})
 config={'mode':0,'cudagraph_mode':'FULL_AND_PIECEWISE','max_prefill_cudagraph_capture_tokens':8192}
 args=['bash',str(W/'start.sh'),'--enable-force-include-usage','--enable-prompt-tokens-details','--scheduler-cls','prose_tuning_scheduler.TunableDecodeFirstScheduler','--compilation-config',json.dumps(config),'--prefix-cache-retention-interval','1024','--enable-expert-parallel','--all2all-backend','allgather_reducescatter','--middleware','prose_admin.CacheReset']
 extra={'PROSE_PATCH_PATH':str(W)+':'+str(OLD/'tp4-ep')+':'+str(OLD/'tuning'),'PROSE_ENABLE_B12X_TP4_EP':'1','PROSE_SCHED_CONTROL':str(control),'VLLM_USE_BREAKABLE_CUDAGRAPH':'1','NCCL_PROTO':'AllReduce:Simple','NCCL_MIN_NCHANNELS':'16','NCCL_MAX_NCHANNELS':'16','PYTHONDONTWRITEBYTECODE':'1'}
 args.extend(extra_args)
 extra.update(env_overrides or {})
 env=os.environ.copy()
 for k in list(env):
  if k.startswith(('VLLM_','NCCL_','DG_','B12X_','FLASHINFER_','PROSE_')) or k in ['PYTHONPATH','CUDA_VISIBLE_DEVICES']:env.pop(k)
 env.update(extra)
 save(r/'launch.json',{'args':args,'env':extra,'gpu_ids':[0,1,2,3],'start_sha256':hashlib.sha256((W/'start.sh').read_bytes()).hexdigest()})
 proc=subprocess.Popen(args,cwd=P,env=env,stdout=(r/'service.log').open('ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
 (r/'service.pid').write_text(str(proc.pid));(W/'service.pid').write_text(str(proc.pid));save(W/'current.json',{'run':name,'pid':proc.pid})
 print('service starting',proc.pid,flush=True)
 for _ in range(600):
  if proc.poll() is not None:raise RuntimeError('service exited; inspect service.log')
  try:request('/health',timeout=3);break
  except Exception:time.sleep(5)
 else:raise RuntimeError('readiness timeout; process retained')
 print('service healthy',proc.pid,flush=True);golden(r)
 if qualify_only:return {'service_pid':proc.pid,'run':name,'qualification_only':True}
 summary=official(r,fresh_process=True)
 receipt=Path(str(control)+'.applied.json')
 if receipt.exists():(r/'scheduler-applied.json').write_bytes(receipt.read_bytes())
 return summary
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--name',required=True);ap.add_argument('--budget',type=int,default=4096);args=ap.parse_args()
 try:start(args.name,args.budget)
 except BaseException as e:
  save(W/'last-error.json',{'type':type(e).__name__,'message':str(e),'time':time.time()});raise
