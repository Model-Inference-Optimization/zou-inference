from pathlib import Path
import json,time,subprocess,urllib.request
R=Path(__file__).resolve().parents[1];ID='k1-dp4-001';O=R/'results'/ID
pid=json.loads((O/'launch.json').read_text())['pid'];end=time.monotonic()+900
while time.monotonic()<end:
 assert Path('/proc',str(pid)).exists(),'Ownedprocessexited'
 s=(O/'service.log').read_text(errors='replace')
 if 'Engine core initialization failed' in s:raise RuntimeError('K1startupfailed')
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=3) as f:assert f.status==200
  break
 except OSError:time.sleep(5)
else:raise RuntimeError('Readinessdeadline')
assert s.count('[task3-k1] ')==4,'Expected4K1workerinstalls'
print('K1readyspecoff; model74requestcanary',flush=True)
q=subprocess.run(['python3','-B',str(R/'scripts/mixed_correctness_gate_20261129.py'),ID],cwd=R)
assert q.returncode==0,'K1canaryfailed'
d=json.loads((O/'mixed-correctness-01/status-after.json').read_text());rs=d['results'];assert len(rs)>=1 and all(x['speculator']=='DSparkSpeculator' and x['num_speculative_steps']==1 and x['draft_query_per_req']==1 for x in rs)
print('K1canarypassed; officialsamebench',flush=True)
q=subprocess.run(['python3','-B',str(R/'scripts/bench_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert q.returncode==0
q=subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert q.returncode==0
