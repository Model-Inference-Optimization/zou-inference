from pathlib import Path
import subprocess
r=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
s='humming-singlepacket-cohort-001';n='synthetic-c64-02'
subprocess.run(['python3','-B',str(r/'scripts/bench_c64.py'),s,n],cwd=r,check=True)
subprocess.run(['python3','-B',str(r/'scripts/audit_c64.py'),s,n],cwd=r,check=True)
