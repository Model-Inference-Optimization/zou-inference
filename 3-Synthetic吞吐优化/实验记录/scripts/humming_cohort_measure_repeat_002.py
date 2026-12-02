from pathlib import Path
import subprocess,json
R=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127');ID='humming-cohort-native-002'
subprocess.run(['python3','-B',str(R/'scripts/bench_c64.py'),ID,'synthetic-c64-02'],check=True,cwd=R)
subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),ID,'synthetic-c64-02'],check=True,cwd=R)
