from pathlib import Path
import subprocess,json
r=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127');name='quota-own-001';rd=r/'results'/name/'synthetic-c64-02'
subprocess.run(['python3','-u','-B',str(r/'scripts/bench_c64.py'),name,'synthetic-c64-02'],check=True)
with (rd/'service-log-offset-after.json').open('x') as f:json.dump({'offset':(rd.parent/'service.log').stat().st_size},f)
subprocess.run(['python3','-B',str(r/'scripts/audit_c64.py'),name,'synthetic-c64-02'],check=True)
subprocess.run(['python3','-B',str(r/'scripts/audit_quota_observations.py'),name,'synthetic-c64-02'],check=True)
