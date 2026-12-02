"""Pinned GPU4567 launcher; no process stopping or installed-file writes."""
import hashlib,json,os,socket,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;T=ROOT.parents[2]
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def launch(config):
 import verify
 cfg=json.loads(config.read_text());os.environ["TASK4_PACKET4567_SHA256"]=cfg["environment"]["TASK4_PACKET4567_SHA256"];packet_locks=verify.verify()
 from packet4567.operator_receipt import validate
 validate(cfg["environment"]["TASK4_PACKET_OPERATOR_GATE"])
 cfg=json.loads(config.read_text());env=cfg['environment'];run=cfg['id'];out=T/'results'/run
 import build
 assert cfg==build.build(Path(cfg['packet4567']['parent']),run,Path(cfg['packet4567']['operator_gate'])), 'Exact parent/candidate build required'
 assert env['CUDA_VISIBLE_DEVICES']=='4,5,6,7'and cfg['gpu_ids']==[4,5,6,7]
 assert cfg['argv'][1]==str(ROOT/'entry.py')and cfg['argv'][cfg['argv'].index('--port')+1]=='18131'
 assert not out.exists(),'Fresh results required'
 old=T/'work/agentx-c64-gpu0123-20261130/ep-performance-cache-v1';sys.path.insert(0,str(old))
 from contracts import verify,verify_base
 locks=verify(env['TASK4_NATIVE_CACHE_SHA256'])|verify_base(json.loads(env['TASK4_CACHE_BASEPINS']))|packet_locks
 import modules
 modules.install()
 import task4_agentx_tmpfs_guard as guard
 owner=guard.read_owner(cfg['tmpfs_candidate']['root'],run)
 assert owner['config_sha256']==digest(config)and owner['mount_bytes']==384*(1<<30)
 for p in [ROOT/'entry.py',ROOT/'device_rebind.py',ROOT/'device-sources.json',ROOT/'launch.py',config]:locks[str(p)]=digest(p)
 rows=subprocess.check_output(['nvidia-smi','-i','4,5,6,7','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
 assert len(rows)==4 and {int(x.split(',')[0])for x in rows}=={4,5,6,7}and all(int(x.split(',')[1])==0 for x in rows),rows
 with socket.socket()as s:s.bind(('127.0.0.1',18131))
 out.mkdir();(out/'workload-snapshots').mkdir();(out/'effective-config.json').write_bytes(config.read_bytes());(out/'source-manifest.json').write_text(json.dumps(locks,indent=2))
 with(out/'service.log').open('xb',buffering=0)as log:p=subprocess.Popen(cfg['argv'],cwd=cfg['cwd'],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 ticks=int(Path('/proc',str(p.pid),'stat').read_text().rsplit(')',1)[1].split()[19]);receipt=dict(id=run,pid=p.pid,start_ticks=ticks,pgid=os.getpgid(p.pid),gpu_ids=[4,5,6,7],port=18131,config=str(out/'effective-config.json'),source_manifest=str(out/'source-manifest.json'),clean_environment=True,formal_eligible=False)
 (out/'launch.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--config',type=Path);a=p.parse_args()
 if a.run:
  if a.config is None:raise RuntimeError('Explicit config')
  launch(a.config.resolve())
 else:print(json.dumps(dict(run=False,GPU_used=False,network=False)))
