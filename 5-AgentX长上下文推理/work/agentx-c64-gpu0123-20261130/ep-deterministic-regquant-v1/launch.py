"""Root-only exact clean EPdiag launch; default CPU plan, no stopping."""
import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from build_config import make_config,PACKAGE,ROOT,W,VENV

SAFE_ENV=dict(PATH='/usr/bin:/bin:/usr/sbin:/sbin',LANG='C.UTF-8',LC_ALL='C.UTF-8')


def sha(path):return sha256(Path(path).read_bytes()).hexdigest()
def write(path,data):
    with Path(path).open('x')as f:json.dump(data,f,indent=2)


def verify_package():
    actual=Path(__file__).resolve().parent
    if actual!=PACKAGE:raise RuntimeError('Stage exact isolated EP diagnostic package path')
    manifest=PACKAGE/'manifest.json';data=json.loads(manifest.read_text())
    allowed=set(data['files'])|{'manifest.json'}
    files={str(f.relative_to(PACKAGE))for f in PACKAGE.rglob('*')if f.is_file()}
    if files!=allowed or any(f.is_symlink()for f in PACKAGE.rglob('*')):raise RuntimeError('Exactsourceonly package, no extras/symlinks/bytecode')
    for name,want in data['files'].items():
        if sha(PACKAGE/name)!=want:raise RuntimeError('Package drift '+name)
    return {str(PACKAGE/name):want for name,want in data['files'].items()}|{str(manifest):sha(manifest)}


def launch(config,execute):
    source=config.resolve()
    if source.parent!=W/'configs':raise RuntimeError('Own configs directory only')
    cfg=json.loads(source.read_text());expected=make_config(cfg['id'],cfg['environment'].get('TASK4_EP_DIAG_FC1_GATE'))
    if cfg!=expected:raise RuntimeError('Config differs from exact clean EPdiag builder')
    out=ROOT/'results'/cfg['id']
    if out.exists():raise RuntimeError('Fresh generation results required')
    if not execute:return dict(execute=False,GPU_used=False,network=False,config=str(source),formal_submission=False,stop_processes=False)
    if 'TASK4_EP_DIAG_FC1_GATE'not in cfg['environment']:raise RuntimeError('StandaloneFC1det gate required before model launch')
    manifest=verify_package();native=json.loads((PACKAGE/'native-pins.json').read_text())
    for name,want in native.items():
        if sha(name)!=want:raise RuntimeError('Native source drift '+name)
    manifest.update(native)
    for name,want in cfg['provenance']['source_pins'].items():
        path=VENV/'lib/python3.12/site-packages'/(name.replace('.','/')+'.py')
        if sha(path)!=want:raise RuntimeError('Indexer source drift '+name)
        manifest[str(path)]=want
    for path in(VENV/'bin/python',VENV/'bin/vllm'):manifest[str(path)]=sha(path)
    # Read only physical0–3. Never stop/reset any GPU or process here.
    observed=subprocess.check_output(['nvidia-smi','-i','0,1,2,3','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True,env=SAFE_ENV).splitlines()
    if len(observed)!=4 or{int(row.split(',')[0])for row in observed}!={0,1,2,3}or any(int(row.split(',')[1])!=0 for row in observed):raise RuntimeError('GPU0123 must be empty')
    pids=subprocess.check_output(['nvidia-smi','-i','0,1,2,3','--query-compute-apps=pid','--format=csv,noheader'],text=True,env=SAFE_ENV).strip()
    if pids:raise RuntimeError('GPU0123 occupied; stop nothing')
    with socket.socket()as s:s.bind(('127.0.0.1',18121))
    if os.getuid()!=__import__('pwd').getpwnam('zoujiarui').pw_uid:raise RuntimeError('Own account required')
    out.mkdir();(out/'workload-snapshots').mkdir();write(out/'effective-config.json',cfg);write(out/'source-manifest.json',manifest)
    with(out/'service.log').open('xb',buffering=0)as log:
        proc=subprocess.Popen(cfg['argv'],cwd=cfg['cwd'],env=cfg['environment'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    ticks=int(Path('/proc',str(proc.pid),'stat').read_text().rsplit(')',1)[1].split()[19])
    receipt=dict(id=cfg['id'],pid=proc.pid,start_ticks=ticks,pgid=os.getpgid(proc.pid),gpu_ids=[0,1,2,3],port=18121,config=str(out/'effective-config.json'),source_manifest=str(out/'source-manifest.json'),clean_environment=True,formal_eligible=False)
    write(out/'launch.json',receipt);return receipt


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',type=Path);ap.add_argument('--run',action='store_true');a=ap.parse_args()
    if a.config is None:print(json.dumps(dict(execute=False,GPU_used=False,network=False,formal_submission=False,requires='Explicit exact own config +--run')))
    else:print(json.dumps(launch(a.config,a.run),indent=2))
