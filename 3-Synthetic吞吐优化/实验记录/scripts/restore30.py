from pathlib import Path
import json,datetime,shutil,subprocess,hashlib
r=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
old='cohort60s-001';parent='cohort30s-001';new='cohort30s-selected-001'
cfg=json.loads((r/'configs'/(parent+'.json')).read_text());cfg=json.loads(json.dumps(cfg).replace(parent,new))
cfg['id']=new;cfg['created_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
cfg['environment']['TMPDIR']='/home/zoujiarui/aiinfra/task4/work/syn0123-ipc/w3011'
cfg['changes']=['Restore selected30s cohort config after60s screen; identical to cohort30s-001','Preserve independent service/cache/result directory']
(r/'results'/new/'profiles').mkdir(parents=True);Path(cfg['environment']['TMPDIR']).mkdir(parents=True)
shutil.copytree(r/'runtime/cache'/parent,r/'runtime/cache'/new,ignore=shutil.ignore_patterns('phase','tmp','pycache'))
with (r/'configs'/(new+'.json')).open('x') as f:json.dump(cfg,f,indent=2)
subprocess.run(['python3','-B',str(r/'scripts/stop_owned.py'),old],check=True)
subprocess.run(['python3','-B',str(r/'scripts/launch_baseline.py'),new],check=True)
raise SystemExit(subprocess.run(['python3','-u','-B',str(r/'scripts/wait_then_bench.py'),new],cwd=r).returncode)
