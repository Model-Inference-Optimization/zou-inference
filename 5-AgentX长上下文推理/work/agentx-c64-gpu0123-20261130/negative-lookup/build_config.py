#!/usr/bin/env python3
"""Prepare a new negative-probe generation from the exact combo-v2 parent."""
import argparse,copy,datetime,hashlib,json,re
from pathlib import Path
ROOT=Path('/home/zoujiarui/aiinfra/task4')
WORK=ROOT/'work/agentx-c64-gpu0123-20261130'
OVERLAY=WORK/'negative-lookup'
PARENT_SHA='53eac70fc122ebbee343e58fdcef3696d053c4044bd9d872a7eb5a73bcf43327'
PARENT_ID='agentx-2000-combo-v2-20261130T042707Z-f4677608'
PATHS=[str(WORK/'combo-v2/startup'),str(WORK/'combo-v2'),
       str(WORK/'cache-candidates/runtime/patches'),str(ROOT/'runtime/candidates/workload_router'),
       str(ROOT/'runtime'),str(ROOT/'runtime/patches'),str(ROOT/'work/peak006-nccl-ab')]
def opt(a,k):
    if a.count(k)!=1:raise ValueError('Expected one '+k)
    return a[a.index(k)+1]
def setopt(a,k,v):
    opt(a,k);a[a.index(k)+1]=v
def prepare(raw,parent_path,run):
    if hashlib.sha256(raw).hexdigest()!=PARENT_SHA:raise ValueError('Exact reviewed combo-v2 parent bytes required')
    parent=json.loads(raw);a=parent['argv'];e=parent['environment']
    if parent['id']!=PARENT_ID or not re.fullmatch(r'agentx-2000-[A-Za-z0-9_-]+',run)or run==PARENT_ID:
        raise ValueError('Fresh isolated AgentX run required')
    if parent['gpu_ids']!=[0,1,2,3]or e.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3':raise ValueError('GPU0123 only')
    if e['PYTHONPATH'].split(':')!=PATHS:raise ValueError('Exact reviewed source order required')
    for k,v in {'--port':'18121','--kv-offloading-size':'96','--scheduler-cls':'task4_agentx_remaining_prefill.RemainingReadyKVPrefillScheduler',
                '--worker-extension-cls':'task4_agentx_combo_k5.AgentXComboK5WorkerExtension','--max-num-batched-tokens':'8576','--max-model-len':'327680'}.items():
        if opt(a,k)!=v:raise ValueError('Parent invariant '+k)
    if e.get('TASK4_AGENTX_NEW_WORK_WEIGHT')!='4'or e.get('TASK3_SPEC_TOKENS')!='5':raise ValueError('Retain β4/K5')
    cfg=copy.deepcopy(parent);a=cfg['argv'];e=cfg['environment'];out=ROOT/'results'/run
    kv=json.loads(opt(a,'--kv-transfer-config'));tiers=kv['kv_connector_extra_config']['secondary_tiers']
    if len(tiers)!=1:raise ValueError('One bounded filesystem tier required')
    tier=tiers[0];oldroot=str(ROOT/'results'/PARENT_ID/'shared-kv')
    if tier['type']!='AgentXBufferedFileSystemTierManager'or tier['module_path']!='task4_agentx_buffered_fs'or tier['root_dir']!=oldroot or tier['backpressure']['root_dir']!=oldroot:
        raise ValueError('Original bounded buffered tier required')
    tier.update(type='AgentXNegativeProbeFileSystemTierManager',module_path='task4_agentx_negative_lookup',
        negative_probe_max=64,negative_probe_budget_ms=2.,root_dir=str(out/'shared-kv'))
    tier['backpressure']['root_dir']=str(out/'shared-kv')
    setopt(a,'--kv-transfer-config',json.dumps(kv,separators=(',',':')))
    profile=json.loads(opt(a,'--profiler-config'));profile['torch_profiler_dir']=str(out/'profiles')
    setopt(a,'--profiler-config',json.dumps(profile))
    e.update(TASK4_LAUNCH_GENERATION=run,TASK4_WORKLOAD_SNAPSHOT_ROOT=str(out/'workload-snapshots'),
        PYTHONPATH=':'.join([*PATHS[:2],str(OVERLAY),*PATHS[2:]]))
    if 'TASK4_WORKLOAD_GENERATION'in e or 'TASK4_WORKLOAD_SNAPSHOT_DIR'in e:
        raise ValueError('Do not retain stale runtime process-local generation')
    cfg.update(id=run,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),log=str(out/'service.log'),
        reference_pid=None,parent_config=str(parent_path),parent_sha256=PARENT_SHA)
    cfg.setdefault('changes',[]).append('Bounded true-ENOENT metadata fastpath; existing files retain native asynchronous lookup;64probes/2ms per schedule step')
    cfg['negative_lookup']=dict(root=str(OVERLAY),parent_id=PARENT_ID,parent_sha256=PARENT_SHA,
        max_probes=64,probe_budget_ms=2.,native_positive_lookup=True,GPU_qualified=False,formal_score=None)
    return cfg
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',required=True,type=Path)
    p.add_argument('--run-id',required=True);p.add_argument('--output',type=Path);args=p.parse_args()
    text=json.dumps(prepare(args.parent.read_bytes(),args.parent,args.run_id),indent=2)+'\n'
    if args.output:
        with args.output.open('x')as f:f.write(text)
    else:print(text,end='')
if __name__=='__main__':main()
