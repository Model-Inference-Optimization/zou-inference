from pathlib import Path
import json,time,subprocess,urllib.request,os
R=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127');ID='k2-cohort-packet-001';D=R/'results'/ID
pid=json.loads((D/'launch.json').read_text())['pid']
for attempt in range(240):
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=3) as f:assert f.status==200
  break
 except OSError:
  if not Path('/proc',str(pid)).exists():raise RuntimeError('owned service exited')
  if attempt%6==0:
   lines=(D/'service.log').read_text(errors='replace').splitlines();print(json.dumps({'phase':'starting','attempt':attempt,'tail':lines[-3:]}),flush=True)
  time.sleep(5)
else:raise RuntimeError('startup deadline')
log=(D/'service.log').read_text(errors='replace')
assert log.count('[syn-k2-context-profile]')==4
assert 'Capturing CUDA graphs' in log
subprocess.run(['python3','-B',str(R/'scripts/short_context_canary_001.py'),ID],check=True,cwd=R)
canary=json.loads((D/'short-context-canary-001/summary.json').read_text());assert canary['passed_smoke'] and canary['requests']==74
subprocess.run(['python3','-B',str(R/'scripts/bench_c64.py'),ID,'synthetic-c64-01'],check=True,cwd=R)
subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),ID,'synthetic-c64-01'],check=True,cwd=R)
