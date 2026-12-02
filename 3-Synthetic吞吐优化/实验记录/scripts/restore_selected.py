from pathlib import Path
import json,datetime,shutil,subprocess,hashlib
r=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
old='partial-prefill-001';parent='cohort10s-nooffload-001';new='cohort10s-selected-001'
cfg=json.loads((r/'configs'/(new+'.json')).read_text())
assert cfg['argv'][cfg['argv'].index('--scheduler-cls')+1]=='balanced_k4_20261115.scheduler.BalancedK4Scheduler'
assert '--kv-offloading-size' not in cfg['argv']
assert cfg['environment']['CUDA_VISIBLE_DEVICES']=='0,1,2,3'
(r/'results'/new/'profiles').mkdir(parents=True)
Path(cfg['environment']['TMPDIR']).mkdir(parents=True)
shutil.copytree(r/'runtime/cache'/parent,r/'runtime/cache'/new,ignore=shutil.ignore_patterns('phase','tmp','pycache'))
print('Restoring tested configuration',flush=True)
subprocess.run(['python3','-B',str(r/'scripts/stop_owned.py'),old],check=True)
subprocess.run(['python3','-B',str(r/'scripts/launch_baseline.py'),new],check=True)
print('Waiting for health and confirmation benchmark',flush=True)
ret=subprocess.run(['python3','-u','-B',str(r/'scripts/wait_then_bench.py'),new],cwd=r)
print('confirmation controller returned',ret.returncode,flush=True)
if ret.returncode==0:
 subprocess.run(['python3','-B',str(r/'scripts/audit_c64.py'),new,'synthetic-c64-01'],check=True)
raise SystemExit(ret.returncode)
