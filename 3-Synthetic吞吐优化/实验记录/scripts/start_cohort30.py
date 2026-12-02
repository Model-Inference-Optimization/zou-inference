from pathlib import Path
import json,datetime,shutil,subprocess,time,hashlib
r=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
old='cohort10s-selected-001';new='cohort30s-001'
diag=r/'results'/old/'diagnostic-c64-3000-01'
deadline=time.monotonic()+600
while not (diag/'artifact-manifest.json').exists() and time.monotonic()<deadline:time.sleep(5)
assert (diag/'artifact-manifest.json').exists()
assert json.loads((diag/'terminal-status.json').read_text())['status']=='completed'
assert json.loads((r/'runtime/patches/cohort_window/cpu-gate.json').read_text())['passed']
cfg=json.loads((r/'configs'/(old+'.json')).read_text())
cfg=json.loads(json.dumps(cfg).replace(old,new));cfg['id']=new
cfg['created_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
i=cfg['argv'].index('--scheduler-cls');cfg['argv'][i+1]='cohort_window.scheduler.ExtendedCohortScheduler'
cfg['environment']['SYN_COHORT_MAX_WAIT_MS']='30000'
cfg['environment']['TMPDIR']='/home/zoujiarui/aiinfra/task4/work/syn0123-ipc/w3001'
cfg['changes']=['Only tuning change: cohort age cap10s->30s via isolated coordinator subclass','Original quota,cold prefill,native fallbacks,decode math unchanged','Official C64 work and all timing unchanged; TTFT tradeoff measured']
(r/'results'/new/'profiles').mkdir(parents=True)
Path(cfg['environment']['TMPDIR']).mkdir(parents=True)
shutil.copytree(r/'runtime/cache'/old,r/'runtime/cache'/new,ignore=shutil.ignore_patterns('phase','tmp','pycache'))
with (r/'configs'/(new+'.json')).open('x') as f:json.dump(cfg,f,indent=2)
with (r/'results'/new/'source-manifest.json').open('x') as f:json.dump({str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (r/'runtime/patches/cohort_window').glob('*.py')},f,indent=2)
subprocess.run(['python3','-B',str(r/'scripts/stop_owned.py'),old],check=True)
subprocess.run(['python3','-B',str(r/'scripts/launch_baseline.py'),new],check=True)
raise SystemExit(subprocess.run(['python3','-u','-B',str(r/'scripts/wait_then_bench.py'),new],cwd=r).returncode)
