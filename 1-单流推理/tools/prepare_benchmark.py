#!/usr/bin/env python3
"""Create a fresh short-code anchor config for the archived unchanged matrix runner."""
from pathlib import Path
import argparse,json,subprocess,sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import bundle_paths,digest,gpus,write_new
CONFIG='outputs/bench/sota-baseline-20261103/control/post-screening-20261103-six-round-a/config.json'
CORPUS='outputs/bench/workloads/sota-matrix-v1/anchor.jsonl'
CORPUS_SHA='89b1acd023a6ea9cdebc636d94aea440f27f3b188361ea19866129429f56448e'

def prepare(root,run,model,port,ids):
    root,source=bundle_paths(root);run=Path(run).expanduser().absolute();model=Path(model).expanduser().resolve()
    identity=json.loads((run/'identity.json').read_text())
    if identity.get('mode')!='execute':raise ValueError('Require the launch identity of an actual explicitly executed launch')
    if identity.get('source_archive')!=str(root):raise ValueError('Bundle root differs from launch identity')
    if identity.get('run_dir')!=str(run) or identity.get('model_path')!=str(model) or identity.get('physical_gpus')!=ids or identity.get('port')!=port:raise ValueError('Arguments do not match launch identity')
    keys=('model_revision','framework_revision','launch_config')
    if any(not identity.get(k) for k in keys):raise ValueError('Current identity hashes missing')
    if digest(source/CORPUS)!=CORPUS_SHA:raise ValueError('Archived exact anchor corpus hash mismatch')
    cfg=json.loads((source/CONFIG).read_text())
    if cfg['axes']!={'isl_tokens':[169],'osl_tokens':[512],'content':['code'],'concurrency':[1],'cache_state':['cold'],'arrival':[{'mode':'closed-loop','rate':None}]}:raise ValueError('Archived anchor axes changed')
    expected={'duration_s':300,'warmup_duration_s':4,'warmup_rounds':1,'repeats':6,'target_requests':20,'legacy_anchor_payload':True,'continuous_usage':False,'isl_tolerance_tokens':0}
    if any(cfg['measurement'].get(k)!=v for k,v in expected.items()):raise ValueError('Archived anchor measurement contract changed')
    cfg['server']['url']='http://127.0.0.1:'+str(port);cfg['server']['tokenizer_path']=str(model)
    cfg['server']['fingerprint']={k:identity[k] for k in keys};cfg['server'].pop('verified_manifest',None)
    cfg['corpora']['code']['path']=str(source/CORPUS);cfg['isolation']['gpu_ids']=ids
    return cfg,source,identity

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle-root',required=True);p.add_argument('--run-dir',required=True);p.add_argument('--model',required=True);p.add_argument('--port',type=int,default=8012);p.add_argument('--gpus',default='0,1,2,3');p.add_argument('--plan',action='store_true',help='also invoke original matrix --plan (no service/GPU access)');a=p.parse_args()
    ids=gpus(a.gpus);cfg,source,identity=prepare(a.bundle_root,a.run_dir,a.model,a.port,ids)
    run=Path(a.run_dir).expanduser().absolute();config=run/'anchor.json'
    write_new(config,cfg)
    python=identity['versions']['requested_python'];runner=source/'matrix/matrix_run.py';campaign=run/'anchor'
    command=[python,'-S','-B',str(runner),'--config',str(config),'--out',str(campaign),'--plan']
    if a.plan:
        import os
        env=os.environ.copy();env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None)
        subprocess.run(command,check=True,env=env,timeout=30)
    print(json.dumps({'config':str(config),'plan_created':a.plan,'plan_command':command,'run_command':[python,'-B',str(runner),'--config',str(config),'--out',str(campaign),'--run'],'report_command':[python,str(source/'matrix/report_campaign.py'),str(campaign),'--out-report',str(run/'anchor-report')],'service_or_gpu_called':False,'identity_scope':'launch filesystem identity; original runner will record operator_supplied_not_server_verified'},indent=2))
if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError,subprocess.SubprocessError) as e:print(str(e),file=sys.stderr);raise SystemExit(2)
