#!/usr/bin/env python3
"""Pinned Synthetic C64 launcher; default dry-run never starts a service or probes GPUs."""
import argparse
import datetime as dt
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import uuid

ROOT = Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
VENV = Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3')
MODEL = Path('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731')
CONFIG = 'configs/cohort30s-001.json'
CONFIG_SHA = '729d88a34247adb1366ce90bc12a669a37feb3c06e2657ad4d8fab8610e5a33e'
EXPECTED = {'vllm': '0.34.0rc1.dev302+gbe47189f3', 'torch': '2.14.0',
            'flashinfer-python': '0.7.3', 'b12x': '1.5.1', 'triton': '3.8.0'}
CACHE_ENV = {'FLASHINFER_WORKSPACE_BASE':'flashinfer', 'TASK3_FLASHINFER_WORKSPACE_BASE':'flashinfer',
             'XDG_CACHE_HOME':'xdg', 'TRITON_CACHE_DIR':'triton', 'TORCH_EXTENSIONS_DIR':'torch_extensions',
             'CUDA_CACHE_PATH':'cuda', 'VLLM_CACHE_ROOT':'vllm', 'B12X_COMPILE_CACHE_DIR':'b12x',
             'PYTHONPYCACHEPREFIX':'pycache', 'TASK3_PHASE_RUN_DIR':'phase'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_option(command, flag, value):
    if command.count(flag) != 1:
        raise ValueError('Expected exactly one ' + flag)
    command[command.index(flag) + 1] = str(value)


def plan(archive, port=18011, run_id=None):
    if not 1024 <= port <= 65535 or port in (29611,29612):
        raise ValueError('Use a nonprivileged model port distinct from internal29611/29612')
    config_path = archive / CONFIG
    if sha(config_path) != CONFIG_SHA:
        raise ValueError('Pinned cohort30s configuration changed')
    config = json.loads(config_path.read_text())
    command = list(config['argv'])
    if command[:4] != [str(VENV/'bin/python'), str(VENV/'bin/vllm'), 'serve', str(MODEL)]:
        raise ValueError('Unexpected pinned interpreter/CLI/model')
    if config['environment']['CUDA_VISIBLE_DEVICES'] != '0,1,2,3':
        raise ValueError('Archive must select logicalGPU0..3')
    run_id = run_id or dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}',run_id):
        raise ValueError('Invalid run-id')
    run = ROOT/'results/published-runs'/run_id
    cache = ROOT/'runtime/cache/published-runs'/run_id
    # Preserve tuning exactly; change only deployment paths, listener, headers.
    env = dict(config['environment'])
    if any(any(x in k.upper() for x in ('API_KEY','API_TOKEN','AUTHORIZATION','SECRET')) for k in env):
        raise ValueError('Unexpected secret-bearing archived environment')
    changes = []
    for key,suffix in CACHE_ENV.items():
        before = env[key]; env[key] = str(cache/suffix)
        changes.append({'field':'environment.'+key,'from':before,'to':env[key]})
    for key,value in {
        'TMPDIR':'/tmp/syn-'+run_id,
        'PATH':str(VENV/'bin')+':/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin', 'CPATH':'/usr/include/python3.12:/usr/include',
        'PYTHONNOUSERSITE':'1', 'CUDA_VISIBLE_DEVICES':'0,1,2,3',
        'LD_LIBRARY_PATH':'/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64',
        'LANG':'C.UTF-8','TZ':'UTC','HOME':'/root',
    }.items():
        if env.get(key)!=value:changes.append({'field':'environment.'+key,'from':env.get(key),'to':value})
        env[key]=value
    profiler_index=command.index('--profiler-config')+1
    profiler=json.loads(command[profiler_index]); original=profiler['torch_profiler_dir']
    profiler['torch_profiler_dir']=str(run/'profiles')
    command[profiler_index]=json.dumps(profiler)
    changes.append({'field':'profiler.torch_profiler_dir','from':original,'to':profiler['torch_profiler_dir']})
    set_option(command,'--host','0.0.0.0');set_option(command,'--port',port)
    changes.extend([{'field':'--host','from':'127.0.0.1','to':'0.0.0.0'},
                    {'field':'--port','from':'18011','to':str(port)},
                    {'field':'cpu_affinity','from':'taskset -c0-95','to':'container/default affinity'}])
    return {'execute':False,'gpu_probed':False,'service_started':False,
            'archive_config_sha256':CONFIG_SHA,'archive_config':str(config_path),'argv':command,
            'environment':env,'cwd':str(ROOT),'run_id':run_id,'run_directory':str(run),
            'cache_directory':str(cache),'service_log':str(run/'service.log'),
            'logical_gpu_ids':[0,1,2,3],'port':port,'deployment_changes':changes}


def check_dependencies():
    archived=Path('/opt/synthetic-dependency-sources')
    if not archived.is_dir():raise RuntimeError('Archived dependency sources missing')
    checked=0
    installed=VENV/'lib/python3.12/site-packages'
    for source in archived.rglob('*'):
        if source.is_file():
            target=installed/source.relative_to(archived)
            if not target.is_file() or sha(target)!=sha(source):
                raise RuntimeError('Shared c128 dependency differs: '+str(source.relative_to(archived)))
            checked+=1
    if not checked:raise RuntimeError('Empty dependency source archive')
    return checked


def readonly_model():
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        fields=line.split()
        if len(fields)>6 and fields[4]==str(MODEL) and 'ro' in fields[5].split(','):return True
    return False


def execute(archive, result):
    if archive.resolve()!=ROOT or not Path('/.dockerenv').is_file() or os.environ.get('SYN_CANONICAL_CONTAINER')!='1':
        raise RuntimeError('Execute only inside the supplied canonical Docker container')
    capacity_spec=importlib.util.spec_from_file_location('synthetic_host_capacity',Path(__file__).with_name('check_capacity.py'))
    capacity_module=importlib.util.module_from_spec(capacity_spec);capacity_spec.loader.exec_module(capacity_module)
    capacity=capacity_module.check(result['argv'],disk_path=ROOT/'results')
    if not readonly_model():raise RuntimeError('Mount the official model read-only at the canonical path')
    model_metadata=json.loads(Path(__file__).with_name('model-metadata.json').read_text())
    for relative,expected_sha in model_metadata.items():
        if sha(MODEL/relative)!=expected_sha:raise RuntimeError('Official model metadata changed: '+relative)
    dependency_count=check_dependencies()
    versions={name:importlib.metadata.version(name) for name in EXPECTED}
    if versions!=EXPECTED:raise RuntimeError('Pinned installed runtime versions differ')
    # Docker exposes only the authorized four physical devices; never stop work.
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used',
                                    '--format=csv,noheader,nounits'],text=True)
    rows=[line.split(',') for line in output.splitlines() if line.strip()]
    if len(rows)!=4:raise RuntimeError('Container must expose exactly four GPUs')
    if any(int(row[1].strip())!=0 for row in rows):raise RuntimeError('Selected GPUs are occupied')
    for port in (result['port'],29611,29612):
        with socket.socket() as probe:probe.bind(('0.0.0.0',port))
    run=Path(result['run_directory']);cache=Path(result['cache_directory'])
    if run.exists() or cache.exists() or Path(result['environment']['TMPDIR']).exists():
        raise RuntimeError('Fresh run-id required; refusing to overwrite result/cache/IPC paths')
    run.mkdir(parents=True,exist_ok=False);cache.mkdir(parents=True,exist_ok=False)
    for value in {result['environment'][key] for key in CACHE_ENV}|{result['environment']['TMPDIR'],str(run/'profiles')}:
        Path(value).mkdir(parents=True,exist_ok=True)
    result.update({'execute':True,'gpu_probed':True,'runtime_versions':versions,
                   'dependency_sources_verified':dependency_count,'host_capacity_preflight':capacity})
    (run/'launch.json').write_text(json.dumps(result,indent=2)+'\n')
    (run/'config.original.json').write_bytes((archive/CONFIG).read_bytes())
    print(json.dumps({'run':str(run),'service_log':result['service_log']}),flush=True)
    with Path(result['service_log']).open('xb') as log:
        os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
    os.chdir(ROOT)
    os.execve(result['argv'][0],result['argv'],result['environment'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--port',type=int,default=18011)
    ap.add_argument('--run-id')
    ap.add_argument('--check-dependencies',action='store_true')
    ap.add_argument('--execute',action='store_true')
    args=ap.parse_args()
    if args.check_dependencies:
        print(json.dumps({'dependency_sources_verified':check_dependencies(),'gpu_probed':False}));return
    result=plan(args.root,args.port,args.run_id)
    if args.execute:execute(args.root,result)
    else:print(json.dumps(result,indent=2))


if __name__=='__main__':main()
