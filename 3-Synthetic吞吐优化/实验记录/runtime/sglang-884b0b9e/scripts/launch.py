"""Root-run isolated SGLang candidate. This file only starts work when invoked."""
from pathlib import Path
import datetime,hashlib,json,os,socket,subprocess,sys
R=Path(__file__).resolve().parents[1]
W=R.parents[1]
ID='sglang-tp4-k4-001'
C=R/'configs/static-tp4-k4-argv.json'
M=R/'prepared-manifest.json'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads(M.read_text())
if manifest['cpu_resolve']!='ok':raise RuntimeError('CPU resolve not qualified')
for rel,h in manifest['pins'].items():
 if digest(R/rel)!=h:raise RuntimeError('Prepared file changed: '+rel)
for port in (18011,29613):
 with socket.socket() as s:
  if s.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Port occupied: '+str(port))
q=subprocess.check_output(['nvidia-smi','-i','0,1,2,3','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
if q:raise RuntimeError('Physical GPU 0-3 occupied; nothing stopped: '+q)
run=W/'results'/ID
run.mkdir(exist_ok=True)
record_path=run/'launch.json'
log=run/'server.log'
if log.exists() or record_path.exists():raise RuntimeError('Existing launch evidence; use a new run ID')
cache=R/'cache'/ID
for n in ('triton','cuda','torch-extensions','tmp','inductor','tvm','flashinfer'):(cache/n).mkdir(parents=True,exist_ok=True)
(W/'t/sg001').mkdir(parents=True,exist_ok=True)
shared=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3')
cu=shared/'lib/python3.12/site-packages/nvidia/cu13'
env={k:os.environ[k] for k in ('HOME','USER','LOGNAME','LANG','LC_ALL','LC_CTYPE','TZ') if k in os.environ}
env.update({'PATH':str(R/'venv/bin')+':'+str(cu/'bin')+':'+str(shared/'bin')+':/usr/bin:/bin',
 'CUDA_VISIBLE_DEVICES':'0,1,2,3','CUDA_DEVICE_ORDER':'PCI_BUS_ID','CUDA_HOME':str(cu),'CUDA_PATH':str(cu),
 'PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'4',
 'SGLANG_CACHE_DIR':str(cache),'SGLANG_SM120_FLASHMLA_BACKEND':'flashinfer','SGLANG_RAGGED_VERIFY_MODE':'static',
 'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
 'TRITON_CACHE_DIR':str(cache/'triton'),'CUDA_CACHE_PATH':str(cache/'cuda'),
 'TORCH_EXTENSIONS_DIR':str(cache/'torch-extensions'),'TORCHINDUCTOR_CACHE_DIR':str(cache/'inductor'),
 'TVM_FFI_CACHE_DIR':str(cache/'tvm'),'FLASHINFER_WORKSPACE_BASE':str(cache/'flashinfer'),'TMPDIR':str(W/'t/sg001'),
 'CPATH':'/home/zoujiarui/aiinfra/task4/runtime/builddeps/python-headers/usr/include/python3.12:/home/zoujiarui/aiinfra/task4/runtime/builddeps/python-headers/usr/include'})
args=json.loads(C.read_text())
cmd=['taskset','-c','0-95',str(R/'venv/bin/python'),'-B','-m','sglang.launch_server',*args]
record={'id':ID,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpu_ids':[0,1,2,3],
 'argv':cmd,'environment':env,'config':str(C),'manifest_sha256':digest(M),'log':str(log),'source_commit':manifest['commit'],
 'qualification':'CPU only; GPU ABI/model/canary pending; upstream torch pin2.14.1 versus inherited2.14.0'}
with log.open('xb',buffering=0) as f:
 p=subprocess.Popen(cmd,cwd=W,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
record.update(pid=p.pid,pgid=os.getpgid(p.pid))
with record_path.open('x') as f:json.dump(record,f,indent=2)
print(json.dumps(record),flush=True)
