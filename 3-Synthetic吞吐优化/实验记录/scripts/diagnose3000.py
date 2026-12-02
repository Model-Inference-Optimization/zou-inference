from pathlib import Path
import subprocess,json,time,urllib.request,datetime
r=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
service='cohort10s-selected-001';name='diagnostic-c64-3000-01'
out=r/'results'/service/name;out.mkdir()
(out/'diagnostic-classification.json').write_text(json.dumps({'diagnostic_only':True,'never_official_score':True,'reason':'Separate trace to identify decode and mixed collective costs','sampling':'16 iterations after60s into a fixedC64 diagnostic workload'}))
with (out/'controller.log').open('xb',buffering=0) as f:
 bench=subprocess.Popen(['python3','-u','-B',str(r/'scripts/bench_c64.py'),service,name],cwd=r,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
deadline=time.monotonic()+240
while time.monotonic()<deadline:
 p=out/'latest-status.json'
 if p.exists():
  s=json.loads(p.read_text())
  if s['status'] in ['completed','failed','cancelled']:raise RuntimeError('Diagnostic ended before sample')
  if s.get('progress',{}).get('elapsed_s',0)>=60:break
 if bench.poll() is not None:raise RuntimeError('Diagnostic controller exited')
 time.sleep(2)
else:raise RuntimeError('No sampling window reached')
def post(path,data=None):
 req=urllib.request.Request('http://127.0.0.1:18011'+path,data=json.dumps(data or {}).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=60) as f:return f.read().decode()
stamp=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),progress=s.get('progress'),request={'profile_prefix':'syn3000_diag01','delay_iterations':0,'max_iterations':16})
(out/'profile-intent.json').write_text(json.dumps(stamp,indent=2))
print('profiling',stamp,flush=True)
print('start',post('/start_profile',stamp['request']),flush=True)
time.sleep(12)
print('stop',post('/stop_profile'),flush=True)
print('benchmark controller',bench.pid,'remains independent until artifacts collected',flush=True)
