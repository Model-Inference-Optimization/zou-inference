from pathlib import Path
import subprocess,json
R=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127');ID='humming-prequant-cohort-001'
subprocess.run(['python3','-B',str(R/'scripts/bench_c64.py'),ID,'synthetic-c64-02'],cwd=R,check=True)
subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),ID,'synthetic-c64-02'],cwd=R,check=True)
