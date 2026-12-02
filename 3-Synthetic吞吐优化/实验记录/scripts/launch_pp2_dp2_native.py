"""Launch prepared native PP2DP2 only after exact GPU0-3/port ownership checks."""
from pathlib import Path
import datetime,json,os,socket,subprocess,sys,hashlib
ROOT=Path(__file__).resolve().parents[1]
ID='pp2-dp2-k4-001';path=ROOT/'configs'/(ID+'.json');config=json.loads(path.read_text())
assert config['gpu_ids']==[0,1,2,3] and config['cwd']==str(ROOT)
ready=json.loads((ROOT/'results'/ID/'prepared-manifest.json').read_text())
assert ready['CPU_validated'] is True and ready['launched'] is False
for rel,digest in ready['pins'].items():
 if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=digest:raise RuntimeError('Prepared file changed: '+rel)
for port in (18011,29631,29632):
 with socket.socket() as sock:
  if sock.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Experiment port occupied: '+str(port))
pids=subprocess.check_output(['nvidia-smi','-i','0,1,2,3','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
if pids:raise RuntimeError('Physical GPU0-3 occupied; no processes signalled')
# An allowlist excludes inherited provider credentials, research hooks and GPU tuning.
env={k:os.environ[k] for k in ('HOME','USER','LOGNAME','LANG','LC_ALL','LC_CTYPE','TZ') if k in os.environ}
env.update(config['environment'])
assert env['CUDA_VISIBLE_DEVICES']=='0,1,2,3' and env['TASK4_RUNTIME']=='0'
assert not any(k.startswith('TASK3_') for k in env)
assert env['PYTHONPATH']==str(ROOT/'runtime/patches')
assert env['VLLM_PP_LAYER_PARTITION']=='23,20'
assert len(env['TMPDIR'].encode())+1+36<=107
log=Path(config['log']);assert log.parent==ROOT/'results'/ID
record_path=log.parent/'launch.json'
if log.exists() or record_path.exists():raise RuntimeError('Launch evidence exists; do not overwrite')
record={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'run':ID,'gpu_ids':[0,1,2,3],'model_port':18011,'config':str(path),'config_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'log':str(log),'command':['taskset','-c','0-95',*config['argv']]}
with log.open('xb',buffering=0) as output:
 child=subprocess.Popen(record['command'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
record['pid']=child.pid;record['pgid']=os.getpgid(child.pid);assert record['pgid']==child.pid
with record_path.open('x') as f:json.dump(record,f,indent=2)
print(json.dumps(record),flush=True)
