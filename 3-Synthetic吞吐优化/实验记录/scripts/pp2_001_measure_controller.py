from pathlib import Path
import subprocess,json
R=Path(__file__).resolve().parents[1];ID='pp2-dp2-k4-001';O=R/'results'/ID
for script,extra in [('pp2_metadata_controller_001.py',['--label','startup-001']),('pp2_native_canary_001.py',['--label','canary-pp2-001','--metadata-label','startup-001'])]:
 q=subprocess.run(['python3','-B',str(R/'scripts'/script),*extra],cwd=R);assert q.returncode==0,script
print('PP2metadataandcanarypassed; officialbench',flush=True)
q=subprocess.run(['python3','-B',str(R/'scripts/bench_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert q.returncode==0
q=subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert q.returncode==0
