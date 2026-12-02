from pathlib import Path
import json,time,urllib.request,subprocess,hashlib
R=Path(__file__).resolve().parents[1];ID='draft-head-fp8-001';O=R/'results'/ID
launch=json.loads((O/'launch.json').read_text());end=time.monotonic()+1800
def rpc(rank,method,args):
 req=urllib.request.Request('http://127.0.0.1:18011/collective_rpc',data=json.dumps({'method':method,'args':args,'kwargs':{},'timeout':180}).encode(),headers={'Content-Type':'application/json','X-data-parallel-rank':str(rank)})
 with urllib.request.urlopen(req,timeout=200) as f:return json.loads(f.read())
while time.monotonic()<end:
 assert Path('/proc',str(launch['pid'])).exists(),'owned process exited'
 s=(O/'service.log').read_text(errors='replace');assert 'Engine core initialization failed' not in s,'startupfailed'
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=3) as f:assert f.status==200
  break
 except OSError:time.sleep(5)
else:raise RuntimeError('readiness deadline')
rows=[]
for r in range(4):
 x=rpc(r,'draft_head_metadata',['startup-001']);(O/f'metadata-rpc-{r}.json').write_text(json.dumps(x,indent=2))
# Some dev routers ignore rank headers. Require unique files from all real ranks.
for r in range(4):
 p=O/'metadata-startup-001'/f'rank{r}.json';x=json.loads(p.read_text());assert x['rank']==r and x['physical_gpu']==r;rows.append(x)
(O/'metadata-summary.json').write_text(json.dumps({'passed':True,'rows':rows},indent=2));print('Metadata passed',flush=True)
p=subprocess.run(['python3','-B',str(R/'scripts/short_context_canary_001.py'),ID],cwd=R);assert p.returncode==0
print('Smoke passed; original formal bench next',flush=True)
p=subprocess.run(['python3','-B',str(R/'scripts/bench_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert p.returncode==0
p=subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert p.returncode==0
