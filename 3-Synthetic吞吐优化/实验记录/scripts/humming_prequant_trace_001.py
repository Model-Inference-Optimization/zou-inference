from pathlib import Path
import subprocess,time,json,urllib.request,sys,datetime
R=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127');service='humming-prequant-cohort-001';name='synthetic-c64-diagnostic-01';d=R/'results'/service/name;d.mkdir(exist_ok=False)
with (d/'controller.log').open('xb') as f:
 child=subprocess.Popen(['python3','-B',str(R/'scripts/bench_c64.py'),service,name],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,cwd=R)
end=time.monotonic()+240
while time.monotonic()<end:
 p=d/'latest-status.json'
 if p.exists():
  x=json.loads(p.read_text());prog=x.get('progress',{})
  if prog.get('phase')=='measure' and prog.get('elapsed_s',0)>=30:break
 if child.poll() is not None:raise RuntimeError('bench exited before trace trigger')
 time.sleep(2)
else:raise RuntimeError('trace trigger not reached; do not repeat submission')
(d/'trace-trigger-status.json').write_text(json.dumps(x))
body={'profile_prefix':'humming_pq_diag01','delay_iterations':0,'max_iterations':64}
q=urllib.request.Request('http://127.0.0.1:18011/start_profile',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(q,timeout=90) as f:assert f.status==200
print(json.dumps({'phase':'profile-started','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'configuration':body,'score_class':'diagnostic profiler overhead; not selected score'}),flush=True)
rc=child.wait()
assert rc==0,'bench controller failed'
q=urllib.request.Request('http://127.0.0.1:18011/stop_profile',data=b'{}',headers={'Content-Type':'application/json'})
with urllib.request.urlopen(q,timeout=90) as f:assert f.status==200
print(json.dumps({'phase':'bench-finished-profile-stopped','utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}),flush=True)
rc=subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),service,name],cwd=R).returncode
assert rc==0
