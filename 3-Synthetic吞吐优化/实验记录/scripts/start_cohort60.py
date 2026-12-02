from pathlib import Path
import json,datetime,shutil,subprocess,hashlib
r=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
old='cohort30s-001';new='cohort60s-001'
cfg=json.loads((r/'configs'/(old+'.json')).read_text())
cfg=json.loads(json.dumps(cfg).replace(old,new));cfg['id']=new
cfg['created_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
cfg['environment']['SYN_COHORT_MAX_WAIT_MS']='60000'
cfg['environment']['TMPDIR']='/home/zoujiarui/aiinfra/task4/work/syn0123-ipc/w6001'
cfg['changes']=['Only tuning variable: cohort maximum age30s->60s','All work,precision,token accounting unchanged; added TTFT included']
(r/'results'/new/'profiles').mkdir(parents=True)
Path(cfg['environment']['TMPDIR']).mkdir(parents=True)
shutil.copytree(r/'runtime/cache'/old,r/'runtime/cache'/new,ignore=shutil.ignore_patterns('phase','tmp','pycache'))
with (r/'configs'/(new+'.json')).open('x') as f:json.dump(cfg,f,indent=2)
subprocess.run(['python3','-B',str(r/'scripts/stop_owned.py'),old],check=True)
subprocess.run(['python3','-B',str(r/'scripts/launch_baseline.py'),new],check=True)
raise SystemExit(subprocess.run(['python3','-u','-B',str(r/'scripts/wait_then_bench.py'),new],cwd=r).returncode)
