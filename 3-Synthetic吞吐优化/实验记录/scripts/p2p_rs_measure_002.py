from pathlib import Path
import time,json,urllib.request,subprocess,sys,hashlib
R=Path(__file__).resolve().parents[1];ID='p2p-rs-small-002';O=R/'results'/ID
pid=json.loads((O/'launch.json').read_text())['pid'];end=time.monotonic()+1800
def call(method,args):
 body={'method':method,'args':args,'kwargs':{},'timeout':180}
 req=urllib.request.Request('http://127.0.0.1:18011/collective_rpc',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=200) as f:return json.loads(f.read())
while time.monotonic()<end:
 assert Path('/proc',str(pid)).exists(),'owned process exited'
 log=(O/'service.log').read_text(errors='replace')
 assert 'Engine core initialization failed' not in log,'initialization failed'
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=3) as f:assert f.status==200
  break
 except OSError:time.sleep(5)
else:raise RuntimeError('Readiness deadline')
assert log.count('[c64-p2p]')==4,'four installs required'
print('Ready; enable actual-partial audit',flush=True)
(O/'audit-enabled.json').write_text(json.dumps(call('c64_p2p_audit',[True]),indent=2))
p=subprocess.run(['python3','-B',str(R/'scripts/short_context_canary_001.py'),ID],cwd=R);assert p.returncode==0
(O/'audit-disabled.json').write_text(json.dumps(call('c64_p2p_audit',[False]),indent=2))
a=call('c64_p2p_results',[]);(O/'actual-partial-audit.json').write_text(json.dumps(a,indent=2))
print('AUDIT',json.dumps(a),flush=True)
def leaves(x):
 if isinstance(x,dict):
  if 'samples'in x and 'passed'in x:yield x
  else:
   for v in x.values():yield from leaves(v)
 elif isinstance(x,list):
  for v in x:yield from leaves(v)
rows=list(leaves(a));assert len(rows)==4 and all(x['passed'] and len(x['samples'])>0 for x in rows),'actual partial parity not established'
print('Actual partial audit passed; original official benchmark next',flush=True)
p=subprocess.run(['python3','-B',str(R/'scripts/bench_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert p.returncode==0
p=subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert p.returncode==0
(O/'status-after-formal.json').write_text(json.dumps(call('task3_execution_pipeline_status',[]),indent=2))
