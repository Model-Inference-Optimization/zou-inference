from pathlib import Path
import json,time,urllib.request,subprocess,hashlib
R=Path(__file__).resolve().parents[1];ID='int8-rs-decode-001';O=R/'results'/ID
launch=json.loads((O/'launch.json').read_text());end=time.monotonic()+1800
while time.monotonic()<end:
 assert Path('/proc',str(launch['pid'])).exists(),'ownedprocess exited'
 text=(O/'service.log').read_text(errors='replace');assert 'Engine core initialization failed' not in text,'startupfailed'
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=3) as f:assert f.status==200
  break
 except OSError:time.sleep(5)
else:raise RuntimeError('readiness deadline')
x=subprocess.run(['python3','-B',str(R/'scripts/short_context_canary_001.py'),ID],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(O/'canary-controller.log').write_text(x.stdout);print(x.stdout[-1600:],flush=True);assert x.returncode==0
req=urllib.request.Request('http://127.0.0.1:18011/collective_rpc',data=json.dumps({'method':'int8_rs_audit','args':['canary-001'],'kwargs':{},'timeout':240}).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=300) as f:response=json.loads(f.read())
(O/'partial-audit-canary-001-rpc.json').write_text(json.dumps(response,indent=2));rows=[]
for rank in range(4):
 p=O/'partial-audit-canary-001'/f'rank{rank}.json';rec=json.loads(p.read_text());assert rec['rank']==rank and rec['passed'],'realmodelpartial audit failed';rows.append({'rank':rank,'samples':len(rec['samples']),'max_relL2':max(x['relL2'] for x in rec['samples']),'mincosine':min(x['cosine'] for x in rec['samples']),'state':rec['state']})
(O/'partial-audit-canary-001-summary.json').write_text(json.dumps({'passed':True,'records':rows,'full_model_accuracy_established':False},indent=2));print('Actual partial audit',json.dumps(rows),flush=True)
x=subprocess.run(['python3','-B',str(R/'scripts/bench_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert x.returncode==0
x=subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert x.returncode==0
