#!/usr/bin/env python3
"""Prepare aggressive AgentX combo from isolated bufferedK4; never launch or use GPUs."""
import argparse,copy,datetime as dt,hashlib,json,re
from pathlib import Path
ROOT=Path('/home/zoujiarui/aiinfra/task4')
WORK=ROOT/'work/agentx-c64-gpu0123-20261130'
COMBO=WORK/'combo-v2'
CACHE=WORK/'cache-candidates/runtime/patches'
PARENT_PATHS=[str(CACHE),str(ROOT/'runtime/candidates/workload_router'),str(ROOT/'runtime'),str(ROOT/'runtime/patches'),str(ROOT/'work/peak006-nccl-ab')]
SCHEDULERS={'remaining':'task4_agentx_remaining_prefill.RemainingPrefillScheduler',
 'remaining-ready':'task4_agentx_remaining_prefill.RemainingReadyKVPrefillScheduler'}
WORKER='task4_agentx_combo_k5.AgentXComboK5WorkerExtension'

def option(argv,key):
 if argv.count(key)!=1:raise ValueError('Expected one '+key)
 return argv[argv.index(key)+1]
def put(argv,key,value):
 if argv.count(key)!=1:raise ValueError('Expected one '+key)
 argv[argv.index(key)+1]=str(value)
def prepare(parent,run_id,parent_sha,parent_path,scheduler='remaining-ready'):
 if not re.fullmatch(r'agentx-2000-[A-Za-z0-9_-]+',run_id) or parent['id']==run_id:raise ValueError('Fresh AgentX2000 run required')
 if scheduler not in SCHEDULERS:raise ValueError('Unqualified scheduler selection')
 a=parent['argv'];e=parent['environment']
 if parent['gpu_ids']!=[0,1,2,3] or e.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3':raise ValueError('Only isolated GPU0123 parent')
 if a[:4]!=['/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python','/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/vllm','serve','/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731']:raise ValueError('Original model/runtime required')
 checks={'--port':'18121','--tensor-parallel-size':'1','--data-parallel-size':'4','--moe-backend':'b12x','--gpu-memory-utilization':'0.88','--max-num-seqs':'32','--max-num-batched-tokens':'8576','--max-model-len':'327680','--kv-offloading-backend':'native','--kv-offloading-size':'96','--prefill-schedule-interval':'8','--scheduler-cls':'task4_agentx_shared_prefill_6144.SharedPrefill6144Scheduler','--worker-extension-cls':'task4_agentx_transient_reserve.AgentXTransientReserveWorkerExtension'}
 for flag,want in checks.items():
  if option(a,flag)!=want:raise ValueError('Unexpected control '+flag)
 if e.get('TASK3_PHASE_COORD')!='0' or e.get('TASK4_WORKLOAD_ROUTER')!='1' or e.get('TASK4_TRANSIENT_RESERVE_GIB')!='2':raise ValueError('Original workload/reserve required')
 if e.get('PYTHONPATH','').split(':')!=PARENT_PATHS:raise ValueError('Expected exact buffered overlay path order')
 if any(k.startswith('TASK4_AGENTX_') for k in e):raise ValueError('No stacked frontend/cadence overrides')
 spec=json.loads(option(a,'--speculative-config'));graph=json.loads(option(a,'--compilation-config'))
 if spec.get('method')!='dspark' or spec.get('num_speculative_tokens')!=4 or e.get('TASK3_SPEC_TOKENS')!='4' or graph.get('max_decode_cudagraph_capture_tokens')!=160:raise ValueError('Start from exact K4/160 graph control')
 if json.loads(e['TASK3_COMPILATION_CONFIG'])!=graph:raise ValueError('Graph environment/CLI differs')
 kv=json.loads(option(a,'--kv-transfer-config'));extra=kv.get('kv_connector_extra_config',{});tiers=extra.get('secondary_tiers',[])
 if kv.get('kv_connector')!='OffloadingConnector' or kv.get('kv_role')!='kv_both' or extra.get('spec_name')!='TieringOffloadingSpec' or len(tiers)!=1:raise ValueError('Expected original tiered offload')
 tier=tiers[0];oldroot=str(ROOT/'results'/parent['id']/'shared-kv')
 if tier.get('type')!='AgentXBufferedFileSystemTierManager' or tier.get('module_path')!='task4_agentx_buffered_fs' or tier.get('root_dir')!=oldroot or tier.get('backpressure',{}).get('root_dir')!=oldroot or tier['backpressure'].get('min_free_bytes')!=128*2**30:raise ValueError('Expected bounded buffered FS')
 cfg=copy.deepcopy(parent);argv=cfg['argv'];env=cfg['environment'];out=ROOT/'results'/run_id
 spec['num_speculative_tokens']=5;graph['max_decode_cudagraph_capture_tokens']=192
 put(argv,'--speculative-config',json.dumps(spec,separators=(',',':')))
 graphtext=json.dumps(graph,separators=(',',':'));put(argv,'--compilation-config',graphtext)
 put(argv,'--scheduler-cls',SCHEDULERS[scheduler]);put(argv,'--worker-extension-cls',WORKER)
 profile=json.loads(option(argv,'--profiler-config'));profile['torch_profiler_dir']=str(out/'profiles');put(argv,'--profiler-config',json.dumps(profile))
 newroot=str(out/'shared-kv');tier['root_dir']=newroot;tier['backpressure']['root_dir']=newroot
 put(argv,'--kv-transfer-config',json.dumps(kv,separators=(',',':')))
 env.update(TASK3_SPEC_TOKENS='5',TASK3_COMPILATION_CONFIG=graphtext,TASK3_WORKER_EXTENSION_CLS=WORKER,
  TASK4_LAUNCH_GENERATION=run_id,TASK4_WORKLOAD_SNAPSHOT_ROOT=str(out/'workload-snapshots'),
  TASK4_AGENTX_RECOMPUTE_COST='1',TASK4_AGENTX_NEW_WORK_WEIGHT='4',PYTHONPATH=':'.join([str(COMBO/'startup'),str(COMBO),*PARENT_PATHS]))
 for key in ['TASK4_WORKLOAD_GENERATION','TASK4_WORKLOAD_SNAPSHOT_DIR']:env.pop(key,None)
 cfg.update(id=run_id,created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),log=str(out/'service.log'),reference_pid=None,parent_config=str(parent_path),parent_sha256=parent_sha)
 cfg.setdefault('changes',[]).append('Aggressive isolated combo: bufferedFS + nativeK5/192 graph + boundedbeta4 recompute router + remaining-first6144 scheduler ('+scheduler+')')
 cfg['combo']={'root':str(COMBO),'scheduler':SCHEDULERS[scheduler],'worker':WORKER,'router_weight':4,'sources':str(COMBO/'bootstrap-source-pins.json'),'gpu_qualified':False,'formal_score':None}
 return cfg

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--scheduler',choices=SCHEDULERS,default='remaining-ready');p.add_argument('--output',type=Path);a=p.parse_args()
 raw=a.parent.read_bytes();cfg=prepare(json.loads(raw),a.run_id,hashlib.sha256(raw).hexdigest(),a.parent,a.scheduler);text=json.dumps(cfg,indent=2)+'\n'
 if a.output:
  with a.output.open('x') as f:f.write(text)
 else:print(text,end='')
if __name__=='__main__':main()
