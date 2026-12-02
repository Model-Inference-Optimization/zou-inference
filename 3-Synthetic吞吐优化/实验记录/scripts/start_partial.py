from pathlib import Path
import json,datetime,shutil,subprocess,hashlib,traceback
r=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
old='cohort10s-nooffload-001';new='partial-prefill-001'
print('preparation',datetime.datetime.now(datetime.timezone.utc).isoformat(),flush=True)
gate=json.loads((r/'runtime/patches/partial_prefill/cpu-gate.json').read_text());assert gate['passed']
for filename,digest in gate['source_hashes'].items():
 assert hashlib.sha256((r/'runtime/patches/partial_prefill'/filename).read_bytes()).hexdigest()==digest
assert not (r/'configs'/(new+'.json')).exists()
cfg=json.loads((r/'configs'/(old+'.json')).read_text())
cfg=json.loads(json.dumps(cfg).replace(old,new))
cfg['id']=new;cfg['created_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
i=cfg['argv'].index('--scheduler-cls');assert cfg['argv'][i+1]=='balanced_k4_20261115.scheduler.BalancedK4Scheduler'
cfg['argv'][i+1]='partial_prefill.scheduler.PartialPrefillScheduler'
cfg['environment']['TMPDIR']='/home/zoujiarui/aiinfra/task4/work/syn0123-ipc/p101'
cfg['changes']=['Parent cohort10s-nooffload-001; exact same workload and environment','Only scheduling change: partial-rank wall_age_release caps positive prefill quota >1 at1','Full cohort, running prefill and all native fallbacks unchanged','CPU gate3328 decisions,1152 real schedule cases,72 four-process epochs passed']
(r/'results'/new/'profiles').mkdir(parents=True)
Path(cfg['environment']['TMPDIR']).mkdir(parents=True)
shutil.copytree(r/'runtime/cache'/old,r/'runtime/cache'/new,ignore=shutil.ignore_patterns('phase','tmp','pycache'))
with (r/'configs'/(new+'.json')).open('x') as f:json.dump(cfg,f,indent=2)
with (r/'results'/new/'source-manifest.json').open('x') as f:
 json.dump({str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (r/'runtime/patches/partial_prefill').glob('*.py')},f,indent=2)
print('prepared; stopping idle owned parent',flush=True)
subprocess.run(['python3','-B',str(r/'scripts/stop_owned.py'),old],check=True)
subprocess.run(['python3','-B',str(r/'scripts/launch_baseline.py'),new],check=True)
print('launched; waiting for health and official C64',flush=True)
raise SystemExit(subprocess.run(['python3','-u','-B',str(r/'scripts/wait_then_bench.py'),new],cwd=r).returncode)
