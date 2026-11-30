"""Prepare local candidate JSON, never mount/launch or alter parent config."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from task4_agentx_tmpfs_preflight import GIB,WORK,mount_plan

PARENT_SHA='da1cc7435bb6bba3c8d4e261e5c9c8caad01bb48b5c3877e40a5c70848ef4a72'
PARENT_ID='agentx-2000-retention2048-20261130T060954Z-ff568906'


def opt(a,k):
    if a.count(k)!=1:raise ValueError('Expected one '+k)
    return a[a.index(k)+1]


def prepare(raw,run,overlay,mount_gib):
    if hashlib.sha256(raw).hexdigest()!=PARENT_SHA:raise ValueError('Exact current2048effective config bytes required')
    p=json.loads(raw)
    if p['id']!=PARENT_ID or p['gpu_ids']!=[0,1,2,3]or p['environment']['CUDA_VISIBLE_DEVICES']!='0,1,2,3':
        raise ValueError('Exact isolated parent GPU0123 required')
    if run==PARENT_ID:raise ValueError('Fresh run required')
    plan=mount_plan(run,mount_gib);root=plan['target'];overlay=Path(overlay)
    if not overlay.is_absolute()or not overlay.is_relative_to(WORK):raise ValueError('Own work overlay path required')
    x=copy.deepcopy(p);a=x['argv'];e=x['environment']
    if opt(a,'--kv-offloading-size')!='96'or opt(a,'--prefix-cache-retention-interval')!='2048':raise ValueError('Retain384GiBprimary/2048')
    kv=json.loads(opt(a,'--kv-transfer-config'));tier,=kv['kv_connector_extra_config']['secondary_tiers']
    if tier['type']!='AgentXNegativeProbeFileSystemTierManager'or tier['module_path']!='task4_agentx_negative_lookup':raise ValueError('Exact negative native tier required')
    oldroot=tier['root_dir']
    tier.update(type='OwnTmpfsNegativeFileSystemTierManager',module_path='task4_agentx_own_tmpfs',root_dir=root)
    tier['backpressure']=dict(backpressure_cls='task4_agentx_own_tmpfs.OwnTmpfsCapacityDetector',root_dir=root,
        run_id=run,min_free_bytes=16*GIB,file_cap_bytes=(mount_gib-16)*GIB,block_bytes=1003520)
    a[a.index('--kv-transfer-config')+1]=json.dumps(kv,separators=(',',':'))
    oldresults='/home/zoujiarui/aiinfra/task4/results/'+PARENT_ID
    newresults='/home/zoujiarui/aiinfra/task4/results/'+run
    # Only generation-owned output/profile paths change. Source paths pinned in
    # parent provenance remain original and are not globally string-rewritten.
    prof=json.loads(opt(a,'--profiler-config'));prof['torch_profiler_dir']=newresults+'/profiles'
    a[a.index('--profiler-config')+1]=json.dumps(prof,separators=(',',':'))
    e.update(PYTHONPATH=str(overlay)+':'+e['PYTHONPATH'],TASK4_LAUNCH_GENERATION=run,
             TASK4_WORKLOAD_SNAPSHOT_ROOT=newresults+'/workload-snapshots')
    for key in ['TASK4_WORKLOAD_GENERATION','TASK4_WORKLOAD_SNAPSHOT_DIR']:e.pop(key,None)
    x.update(id=run,log=newresults+'/service.log',reference_pid=None)
    x['tmpfs_candidate']=dict(parent_id=PARENT_ID,parent_sha256=PARENT_SHA,root=root,mount_gib=mount_gib,
        file_cap_gib=mount_gib-16,old_root=oldroot,whole_cumulative_store_budget=True,
        GPU_qualified=False,model_qualified=False,formal_score=None,
        semantics='Only immutable sharedKV destination/admission changes; nativepositiveasync/KVbytes/hash/profile retained')
    return x


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--run-id',required=True);p.add_argument('--overlay',type=Path,required=True)
    p.add_argument('--mount-gib',type=int,choices=(320,384),default=384);p.add_argument('--output',type=Path)
    a=p.parse_args();cfg=prepare(a.parent.read_bytes(),a.run_id,a.overlay,a.mount_gib)
    if a.output:
        with a.output.open('x')as f:json.dump(cfg,f,indent=2)
    print(json.dumps(dict(config=cfg,mount_executed=False,server_written=False,GPU_queried=False),indent=2))


if __name__=='__main__':main()
