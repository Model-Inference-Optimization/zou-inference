from pathlib import Path
import json,time,subprocess
R=Path(__file__).resolve().parents[1];O=R/'results/pp4-k4-stagger-002'
pid=json.loads((O/'launch.json').read_text())['pid'];end=time.monotonic()+900
while time.monotonic()<end:
 if (O/'metadata-startup-001-summary.json').exists():break
 log=(R/'records/pp4-stagger-metadata-controller-002.log').read_text(errors='replace')
 if 'Traceback' in log:raise RuntimeError('Metadata controller failed: see retained log')
 assert Path('/proc',str(pid)).exists(),'Owned model exited'
 time.sleep(4)
else:raise RuntimeError('Metadatadeadline')
print('PP4metadatapassed; realmodel75requestcanary',flush=True)
q=subprocess.run(['python3','-B',str(R/'scripts/pp4_stagger_canary_002.py')],cwd=R)
assert q.returncode==0,'PP4modelcanaryfailed'
summary=json.loads((O/'canary-pp4-001/summary.json').read_text());assert summary['GPU_smoke_passed'] and summary['requests']==75
print('PP4canarypassed; officialsamecontractbench',flush=True)
q=subprocess.run(['python3','-B',str(R/'scripts/bench_c64.py'),'pp4-k4-stagger-002','synthetic-c64-01'],cwd=R)
assert q.returncode==0,'Officialbenchcontrollerfailed'
q=subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),'pp4-k4-stagger-002','synthetic-c64-01'],cwd=R)
assert q.returncode==0,'Benchaccountingauditfailed'
