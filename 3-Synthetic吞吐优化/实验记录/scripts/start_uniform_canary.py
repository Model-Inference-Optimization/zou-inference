from pathlib import Path
import json,datetime,shutil,subprocess,hashlib,time,urllib.request
r=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
old='cohort30s-selected-001';new='uniform-k4-canary-001'
p=r/'runtime/patches/uniform_k4_dbo'
gate=json.loads((p/'cpu-evidence.json').read_text());assert gate['passed']
for n,sha in gate['source_hashes'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==sha
cfg=json.loads((r/'configs'/(old+'.json')).read_text());cfg=json.loads(json.dumps(cfg).replace(old,new))
cfg['id']=new;cfg['created_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
i=cfg['argv'].index('--worker-extension-cls')
cfg['argv'][i+1]='uniform_k4_dbo.extension.UniformK4WorkerExtension'
cfg['environment']['TASK3_WORKER_EXTENSION_CLS']=cfg['argv'][i+1]
cfg['environment']['TASK3_UNIFORM_K4_DBO_GRAPH']='1'
cfg['environment']['TMPDIR']='/home/zoujiarui/aiinfra/task4/work/syn0123-ipc/u101'
cfg['changes']=['Independent GPU canary, no official throughput job','Add strictly all-rank uniformq5 two-lane FULL graphs, requests14..32 even','Existing mixed/ragged/drafter paths and256/256 thresholds unchanged']
(r/'results'/new/'profiles').mkdir(parents=True);Path(cfg['environment']['TMPDIR']).mkdir(parents=True)
shutil.copytree(r/'runtime/cache'/old,r/'runtime/cache'/new,ignore=shutil.ignore_patterns('phase','tmp','pycache'))
with (r/'configs'/(new+'.json')).open('x') as f:json.dump(cfg,f,indent=2)
with (r/'results'/new/'source-manifest.json').open('x') as f:json.dump({n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in gate['source_hashes']},f,indent=2)
subprocess.run(['python3','-B',str(r/'scripts/stop_owned.py'),old],check=True)
subprocess.run(['python3','-B',str(r/'scripts/launch_baseline.py'),new],check=True)
pid=json.loads((r/'results'/new/'launch.json').read_text())['pid']
deadline=time.monotonic()+1800
while time.monotonic()<deadline:
 if not Path('/proc',str(pid)).exists():raise RuntimeError('Canary service exited')
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=5) as f:
   if f.status==200:
    print('CANARY READY - no official benchmark launched',flush=True);break
 except OSError:pass
 time.sleep(15)
else:raise RuntimeError('Readiness timeout; inspect retained logs')
