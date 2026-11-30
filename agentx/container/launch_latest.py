#!/usr/bin/env python3
"""Launch the completed 1451.615 C64 K5 configuration; default CPU dry run."""
import argparse,datetime as dt,importlib.util,json,os,uuid
from pathlib import Path
P=Path(__file__).resolve().parent
def load(name,file):
 s=importlib.util.spec_from_file_location(name,P/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('agentx_historical_launcher','launch.py');audit=load('agentx_latest_archive','verify_latest.py')
CANONICAL=old.CANONICAL;NAME=audit.NAME

def plan(root,port=8001,run_id=None):
 root=Path(root).resolve()
 if not 1024<=port<=65535:raise ValueError('Port must be1024..65535')
 cfg=json.loads((root/'results'/NAME/'effective-config.json').read_text())
 if cfg!=json.loads((root/'configs'/(NAME+'.json')).read_text()):raise ValueError('Latest configuration mismatch')
 argv=list(cfg['argv']);env=dict(cfg['environment'])
 if argv[:4]!=[str(old.VENV/'bin/python'),str(old.VENV/'bin/vllm'),'serve',str(old.MODEL)]:raise ValueError('Unexpected runtime/model')
 required={'--scheduler-cls':'task4_agentx_remaining_prefill.RemainingReadyKVPrefillScheduler','--worker-extension-cls':'task4_agentx_combo_k5.AgentXComboK5WorkerExtension','--tensor-parallel-size':'1','--data-parallel-size':'4','--max-model-len':'327680','--kv-offloading-size':'96'}
 for key,want in required.items():
  if argv.count(key)!=1 or argv[argv.index(key)+1]!=want:raise ValueError('Latest option differs '+key)
 if env.get('TASK4_AGENTX_NEW_WORK_WEIGHT')!='4' or env.get('TASK3_SPEC_TOKENS')!='5' or env.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3':raise ValueError('Latest K5/routing/GPU contract differs')
 if any(any(s in k.upper() for s in ['API_KEY','API_TOKEN','AUTH_TOKEN','PASSWORD','SECRET']) for k in env):raise ValueError('Secret-like tuning environment key')
 run_id=run_id or dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
 if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run_id):raise ValueError('Simple fresh run ID required')
 run=CANONICAL/'results/published-runs'/run_id
 old.option(argv,'--host','0.0.0.0');old.option(argv,'--port',port)
 env.update({'CUDA_VISIBLE_DEVICES':'0,1,2,3','PYTHONNOUSERSITE':'1','PATH':str(old.VENV/'bin')+':/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin','LD_LIBRARY_PATH':'/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64','CPATH':'/usr/include/python3.12:/usr/include','LANG':'C.UTF-8','TZ':'UTC','TASK4_LAUNCH_GENERATION':run_id,'TASK4_WORKLOAD_SNAPSHOT_ROOT':str(run/'workload-snapshots')})
 env.pop('TASK4_WORKLOAD_GENERATION',None);env.pop('TASK4_WORKLOAD_SNAPSHOT_DIR',None)
 profiler=json.loads(argv[argv.index('--profiler-config')+1]);profiler['torch_profiler_dir']=str(run/'profiles');old.option(argv,'--profiler-config',json.dumps(profiler))
 transfer=json.loads(argv[argv.index('--kv-transfer-config')+1]);tiers=transfer['kv_connector_extra_config']['secondary_tiers']
 if len(tiers)!=1 or tiers[0]['type']!='AgentXBufferedFileSystemTierManager' or tiers[0]['backpressure']['min_free_bytes']!=128*1024**3:raise ValueError('Expected native buffered FS and128GiB reserve')
 for d in [tiers[0],tiers[0]['backpressure']]:d['root_dir']=str(run/'shared-kv')
 old.option(argv,'--kv-transfer-config',json.dumps(transfer,separators=(',',':')))
 return {'argv':argv,'environment':env,'run_directory':str(run),'port':port,'archived_config':str(CANONICAL/'results'/NAME/'effective-config.json'),'profile':'latest-c64-k5','scope':'C64-only formal record, no full-five-level claim','container_logical_GPUs':[0,1,2,3],'gpu_probed':False,'service_started':False,'source_bytes_changed':False,'host_port_binding_requirement':'127.0.0.1','host_memory_requirement':'384GiB prefault CPU KV plus64GiB headroom,448GiB shm suggested','shared_kv_disk_free_reserve_bytes':128*1024**3}

def execute(root,result):
 if Path(root).resolve()!=CANONICAL or not Path('/.dockerenv').is_file() or os.environ.get('AGENTX_CANONICAL_CONTAINER')!='1':raise RuntimeError('Execute only in supplied canonical Docker container')
 audit.verify(root,old.TASK3,dependencies=True)
 # CPU-only memory capacity validation precedes the inherited GPU availability check.
 cap=old.TASK3/'container/check_capacity.py'
 s=importlib.util.spec_from_file_location('agentx_capacity',cap);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 result['capacity_preflight']=m.check_capacity(cpu_gib_per_rank=96,ranks=4,reserve_gib=64,disk_path=CANONICAL/'results')
 import shutil
 if shutil.disk_usage(CANONICAL/'results').free<128*1024**3+8*1024**3:raise RuntimeError('Buffered KV tier requires >128GiB free disk plus8GiB startup margin')
 old.execute(root,result)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=P.parent);p.add_argument('--port',type=int,default=8001);p.add_argument('--execute',action='store_true');a=p.parse_args();r=plan(a.root,a.port)
 if a.execute:execute(a.root,r)
 else:print(json.dumps(dict(r,execute=False,archive_audit=audit.verify(a.root)),indent=2))
