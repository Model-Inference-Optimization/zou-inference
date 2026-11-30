#!/usr/bin/env python3
"""Pinned effective-config container launcher; default dry run never probes GPUs."""
import argparse
import datetime as dt
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import uuid

spec=importlib.util.spec_from_file_location('agentx_archive_verify',Path(__file__).with_name('verify_archive.py'))
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
CANONICAL=audit.CANONICAL;TASK3=audit.TASK3;PEAK=audit.PEAK
VENV=TASK3/'runtime/venvs/vllm-nightly-be47189f3'
MODEL=Path('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731')
EXPECTED={'vllm':'0.34.0rc1.dev302+gbe47189f3','torch':'2.14.0','flashinfer-python':'0.7.3','b12x':'1.5.1','triton':'3.8.0'}
SERVICE='20261115T150500Z-tp1-dp4-ep1-b12x-offload96-mbt8576-blk256-logits512m-adapt0'

def option(argv,key,value):
    if argv.count(key)!=1:raise ValueError('Expected one option '+key)
    argv[argv.index(key)+1]=str(value)

def plan(root,port=8001,run_id=None):
    root=Path(root).resolve()
    if not 1024<=port<=65535:raise ValueError('Port must be1024..65535')
    cfg=json.loads((root/'results'/PEAK/'effective-config.json').read_text())
    if cfg!=json.loads((root/'configs'/(PEAK+'.json')).read_text()):raise ValueError('Archived config differs')
    argv=list(cfg['argv']);env=dict(cfg['environment'])
    if argv[:4]!=[str(VENV/'bin/python'),str(VENV/'bin/vllm'),'serve',str(MODEL)]:raise ValueError('Unexpected Python/vLLM/model entrypoint')
    if argv[argv.index('--scheduler-cls')+1]!='task4_agentx_shared_prefill_6144.SharedPrefill6144Scheduler':raise ValueError('Unexpected scheduler')
    if argv[argv.index('--worker-extension-cls')+1]!='task4_agentx_transient_reserve.AgentXTransientReserveWorkerExtension':raise ValueError('Unexpected worker')
    if env.get('TASK3_PHASE_COORD')!='0' or env.get('TASK4_WORKLOAD_ROUTER')!='1':raise ValueError('Unexpected routing/phase mode')
    if any(not isinstance(k,str) or not isinstance(v,str) or '\0' in k+v for k,v in env.items()):raise ValueError('Invalid archived environment')
    if any(any(s in k.upper() for s in ['API_KEY','API_TOKEN','AUTH_TOKEN','PASSWORD','SECRET']) for k in env):raise ValueError('Secret-like key in archived tuning environment')
    option(argv,'--host','0.0.0.0');option(argv,'--port',port)
    run_id=run_id or dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run_id):raise ValueError('Simple run ID required')
    run=CANONICAL/'results/published-runs'/run_id
    env.update({'CUDA_VISIBLE_DEVICES':'0,1,2,3','PYTHONNOUSERSITE':'1',
        'PATH':str(VENV/'bin')+':/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
        'LD_LIBRARY_PATH':'/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64',
        'CPATH':'/usr/include/python3.12:/usr/include','LANG':'C.UTF-8','TZ':'UTC',
        'TASK4_LAUNCH_GENERATION':run_id,'TASK4_WORKLOAD_SNAPSHOT_ROOT':str(run/'workload-snapshots')})
    env.pop('TASK4_WORKLOAD_GENERATION',None);env.pop('TASK4_WORKLOAD_SNAPSHOT_DIR',None)
    # Paths and source bytes stay canonical. Only fresh output/cache identity,
    # container binding and logical GPU visibility differ from the archive.
    profiler=json.loads(argv[argv.index('--profiler-config')+1]);profiler['torch_profiler_dir']=str(run/'profiles');option(argv,'--profiler-config',json.dumps(profiler))
    return {'argv':argv,'environment':env,'run_directory':str(run),'port':port,
            'archived_config':str(CANONICAL/'results'/PEAK/'effective-config.json'),
            'container_logical_GPUs':[0,1,2,3],'gpu_probed':False,'service_started':False,
            'source_bytes_changed':False,'host_port_binding_requirement':'127.0.0.1'}

def model_readonly():
    target=str(MODEL).replace(' ',r'\040')
    return any(len(p:=line.split())>6 and p[4]==target and 'ro' in p[5].split(',') for line in Path('/proc/self/mountinfo').read_text().splitlines())

def execute(root,result):
    if Path(root).resolve()!=CANONICAL or not Path('/.dockerenv').is_file() or os.environ.get('AGENTX_CANONICAL_CONTAINER')!='1':raise RuntimeError('Execute only in supplied canonical Docker container')
    checked=audit.verify_archive(root,dependencies=True)
    # The C128 base image provides fixed runtime plus original task3 gates.
    for rel in ['results/c128-querygroup-gate-20261114-retry.json','results/controllers/materialized-fc1-regquant-full-20261115/summary.json','results/controllers/moe-packet-regquant-gpu5-20261114-retry/summary.json']:
        if not (TASK3/rel).is_file():raise RuntimeError('Required C128 base-image gate missing '+rel)
    if not model_readonly():raise RuntimeError('Mount official model directory read-only')
    identity=json.loads((TASK3/'results/service-runs'/SERVICE/'combination.json').read_text())['runtime_identity']['model_metadata_sha256']
    for rel,want in identity.items():
        if audit.digest(MODEL/rel)!=want:raise RuntimeError('Model metadata differs '+rel)
    capspec=importlib.util.spec_from_file_location('agentx_capacity_historical',TASK3/'container/check_capacity.py')
    capacity=importlib.util.module_from_spec(capspec);capspec.loader.exec_module(capacity)
    result['capacity_preflight']=capacity.check_capacity(cpu_gib_per_rank=96,ranks=4,reserve_gib=64,disk_path=CANONICAL/'results')
    versions={name:importlib.metadata.version(name) for name in EXPECTED}
    if versions!=EXPECTED:raise RuntimeError('Pinned runtime versions differ')
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True,env=result['environment'])
    rows=[line.split(',') for line in output.splitlines() if line.strip()]
    if len(rows)!=4 or any(int(row[1].strip())!=0 for row in rows):raise RuntimeError('Docker must expose exactly four unused GPUs; no process will be stopped')
    with socket.socket() as probe:probe.bind(('0.0.0.0',result['port']))
    run=Path(result['run_directory']);run.mkdir(parents=True,exist_ok=False)
    for rel in ['profiles','workload-snapshots']: (run/rel).mkdir()
    env=result['environment']
    for key in ['TMPDIR','XDG_CACHE_HOME','TRITON_CACHE_DIR','TORCH_EXTENSIONS_DIR','CUDA_CACHE_PATH','VLLM_CACHE_ROOT','FLASHINFER_WORKSPACE_BASE','TASK3_FLASHINFER_WORKSPACE_BASE']:
        p=Path(env[key])
        if not p.is_relative_to(CANONICAL/'runtime/cache'):raise RuntimeError('Unexpected cache root '+key)
        p.mkdir(parents=True,exist_ok=True)
    result.update(execute=True,archive_audit=checked,runtime_versions=versions,gpu_probed=True,service_started=True)
    (run/'launch.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'run':str(run),'log':str(run/'service.log')}),flush=True)
    with (run/'service.log').open('xb') as log:os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
    os.execve(result['argv'][0],result['argv'],env)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--port',type=int,default=8001);p.add_argument('--execute',action='store_true');a=p.parse_args()
    result=plan(a.root,a.port)
    if a.execute:execute(a.root,result)
    else:print(json.dumps(dict(result,execute=False,archive_audit=audit.verify_archive(a.root)),indent=2))
