#!/usr/bin/env python3
"""Preview a pinned TP4 single-stream launch; only --execute starts a service."""
from pathlib import Path
import argparse,json,os,shlex,socket,subprocess,sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import VERSIONS,SMALL_MODEL_FILES,bundle_paths,canonical_hash,digest,gpus,installed_sources,metadata,write_new

ENV_ALLOWLIST=('HOME','USER','LOGNAME','PATH','LANG','LC_ALL','TMPDIR','LD_LIBRARY_PATH','CUDA_HOME','CUDA_PATH','CPATH','C_INCLUDE_PATH','CPLUS_INCLUDE_PATH','CC','CXX')
def plan(args):
    root,source=bundle_paths(args.bundle_root);ids=gpus(args.gpus)
    if not 1024<=args.port<=65535:raise ValueError('Port must be in 1024..65535')
    run=Path(args.run_dir).expanduser().absolute()
    if run.exists():raise ValueError('Run directory already exists; choose a new path')
    model=Path(args.model).expanduser().resolve()
    files=[]
    for name in SMALL_MODEL_FILES:
        path=model/name
        if not path.is_file():raise ValueError('Missing model small file: '+str(path))
        files.append({'path':name,'sha256':digest(path),'bytes':path.stat().st_size})
    historical=json.loads((source/'outputs/reports/032-matrix-baseline-preflight/manifest.json').read_text())['files']['model']
    if set(historical)!=set(SMALL_MODEL_FILES):raise ValueError('Historical model identity file set changed')
    for row in files:
        expected=historical[row['path']]
        if row['sha256']!=expected['sha256'] or row['bytes']!=expected['size_bytes']:
            raise ValueError('Official archived model metadata/tokenizer differs: '+row['path'])
    info=metadata(args.python)
    wrong={k:{'wanted':v,'observed':info['versions'].get(k)} for k,v in VERSIONS.items() if (info['versions'].get(k) or '').split('+')[0]!=v}
    if wrong:raise ValueError('Dedicated environment versions differ: '+json.dumps(wrong))
    provenance=json.loads((root/'provenance.json').read_text());dependencies=installed_sources(info,provenance)
    wrong=[x['relative'] for x in dependencies if not x['matches_archive']]
    if wrong:raise ValueError('Installed dependency source differs from archived target: '+', '.join(wrong))
    hook=source/'patch_n128/sitecustomize.py'
    hookwant='a9f82a3b7337948572292697deedc1b361e7a1934c854dc260bfed47d2e62932'
    if digest(hook)!=hookwant:raise ValueError('Archived n128 startup hook hash mismatch')
    env={k:os.environ[k] for k in ENV_ALLOWLIST if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES=','.join(map(str,ids)),B12X_MHC_PDL='1',PYTHONPATH=str(hook.parent),PYTHONNOUSERSITE='1',VIRTUAL_ENV=info['prefix'])
    env['PATH']=str(Path(args.python).expanduser().absolute().parent)+os.pathsep+env.get('PATH','/usr/bin:/bin')
    command=[str(Path(args.python).expanduser().absolute()),'-m','vllm.entrypoints.cli.main','serve',str(model),
        '--served-model-name','deepseek-v4-flash','--trust-remote-code','--tensor-parallel-size','4','--moe-backend','b12x','--no-enable-flashinfer-autotune',
        '--compilation-config','{"max_cudagraph_capture_size":1536}','--attention_config.indexer_kv_dtype','fp8','--kv-cache-dtype','fp8','--max-model-len','163840','--gpu-memory-utilization','0.90',
        '--speculative-config','{"method":"dspark","num_speculative_tokens":5}',
        '--profiler-config',json.dumps({'profiler':'torch','torch_profiler_dir':str(run/'profiles')},separators=(',',':')),'--host','127.0.0.1','--port',str(args.port)]
    # Keep the historical CLI entrypoint; its adjacent vllm console script is
    # part of the explicit dedicated interpreter environment.
    console=Path(args.python).expanduser().absolute().with_name('vllm')
    if not console.is_file():raise ValueError('Dedicated venv vllm console entrypoint missing: '+str(console))
    command=[str(Path(args.python).expanduser().absolute()),str(console),*command[3:]]
    identity={'schema_version':1,'mode':'execute' if args.execute else 'dry_run','model':'DeepSeek-V4-Flash-0731','model_path':str(model),'model_small_files':files,'model_revision':canonical_hash(files),'model_revision_scope':'small config/tokenizer files only; weight shards neither read nor hashed','dependency_sources':dependencies,'framework_revision':canonical_hash(dependencies),'versions':info,'command':command,'environment':env,'startup_hook_sha256':hookwant,'physical_gpus':ids,'port':args.port,'run_dir':str(run),'source_archive':str(root),'historical_score_reproduced':False,'identity_scope':'filesystem metadata and planned launch; not live model or GPU qualification'}
    identity['launch_config']=canonical_hash({'command':command,'environment':env,'hook':hookwant})
    return identity

def check_available(identity):
    ids=','.join(map(str,identity['physical_gpus']))
    p=subprocess.run(['nvidia-smi','--id='+ids,'--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15)
    if p.stdout.strip():raise ValueError('Selected GPUs have compute processes; refusing to disturb them: '+p.stdout.strip())
    s=socket.socket()
    try:s.bind(('127.0.0.1',identity['port']))
    except OSError as e:raise ValueError('Port is busy; no service stopped') from e
    finally:s.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle-root',required=True);p.add_argument('--model',required=True);p.add_argument('--python',required=True);p.add_argument('--run-dir',required=True);p.add_argument('--gpus',default='0,1,2,3');p.add_argument('--port',type=int,default=8012);p.add_argument('--execute',action='store_true');args=p.parse_args()
    identity=plan(args)
    if args.execute:
        check_available(identity)
        run=Path(identity['run_dir']);run.mkdir(parents=True,exist_ok=False);(run/'profiles').mkdir()
        write_new(run/'identity.json',identity)
        with (run/'service.log').open('x') as output:
            proc=subprocess.Popen(identity['command'],stdout=output,stderr=subprocess.STDOUT,env=identity['environment'],start_new_session=True,cwd=identity['source_archive'])
        write_new(run/'launch-receipt.json',{'pid':proc.pid,'command':identity['command'],'identity':'identity.json','note':'process started; startup/canary/formal not qualified'})
        print(json.dumps({'status':'started','pid':proc.pid,'run_dir':str(run),'log':str(run/'service.log')},indent=2))
    else:
        print(json.dumps({'status':'dry_run','command_shell_preview':shlex.join(identity['command']),'identity':identity,'files_written':False,'gpu_queried':False,'service_started':False},indent=2))
if __name__=='__main__':
    try:main()
    except (ValueError,OSError,subprocess.SubprocessError) as e:print(str(e),file=sys.stderr);raise SystemExit(2)
