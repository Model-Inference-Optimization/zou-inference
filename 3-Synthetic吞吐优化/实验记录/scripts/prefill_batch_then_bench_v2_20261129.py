from pathlib import Path
import json,time,urllib.request,subprocess,sys,datetime,hashlib
R=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127');name='prefill-batch-002';d=R/'results'/name
pid=json.loads((d/'launch.json').read_text())['pid'];end=time.monotonic()+1500
while time.monotonic()<end:
 if not Path('/proc',str(pid)).exists():raise RuntimeError('owned service root exited')
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=4) as f:assert f.status==200
  break
 except Exception:time.sleep(10)
else:raise RuntimeError('startup deadline reached; no blind relaunch')
s=(d/'service.log').read_text();assert s.count('[prefill-batch-capacity] ')==4
q=urllib.request.Request('http://127.0.0.1:18011/collective_rpc',data=json.dumps({'method':'prefill_batch_status','args':[],'kwargs':{}}).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(q,timeout=30) as f:state=json.load(f)
(d/'capacity-status-before.json').write_text(json.dumps(state))
print(json.dumps({'phase':'healthy','workers':4,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}),flush=True)
ret=subprocess.run([sys.executable,'-B',str(R/'scripts/mixed_correctness_gate_20261129.py'),name],cwd=R);assert ret.returncode==0,'smoke/transition failed'
# Actual source code plan is immutable throughout model smoke and formal bench.
g=json.loads((R/'runtime/patches/prefill_batch/cpu-evidence-pathfix.json').read_text())
for file,digest in g['source_hashes'].items():assert hashlib.sha256((R/'runtime/patches/prefill_batch'/file).read_bytes()).hexdigest()==digest
ret=subprocess.run([sys.executable,'-B',str(R/'scripts/bench_c64.py'),name,'synthetic-c64-01'],cwd=R);assert ret.returncode==0,'bench controller failed'
ret=subprocess.run([sys.executable,'-B',str(R/'scripts/audit_c64.py'),name,'synthetic-c64-01'],cwd=R);assert ret.returncode==0,'accounting failed'
print(json.dumps({'phase':'done','utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}),flush=True)
