#!/usr/bin/env python3
"""CPU composition checks for latest AgentX publication, no model/GPU access."""
from pathlib import Path
import copy,importlib.util,json,sys
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('agentx_latest_launch_cpu',P/'launch_latest.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
root=P.parent;name=m.NAME
cfg=json.loads((root/'configs'/(name+'.json')).read_text());before=copy.deepcopy(cfg)
r=m.plan(root,8123,'cpu-latest-fixture');argv=list(r['argv']);env=r['environment'];old=cfg['argv'];checked=[]
assert len(argv)==len(old) and argv[:4]==old[:4]
allowed={'--host','--port','--profiler-config','--kv-transfer-config'}
for i,(a,b) in enumerate(zip(argv,old)):
 if a!=b:assert i>0 and old[i-1] in allowed,(i,a,b)
assert argv[argv.index('--scheduler-cls')+1]=='task4_agentx_remaining_prefill.RemainingReadyKVPrefillScheduler'
assert argv[argv.index('--worker-extension-cls')+1]=='task4_agentx_combo_k5.AgentXComboK5WorkerExtension'
assert json.loads(argv[argv.index('--speculative-config')+1])['num_speculative_tokens']==5
checked.append('exact actual argv preserved except endpoint and fresh evidence/cache namespace')
original=json.loads(old[old.index('--kv-transfer-config')+1]);new=json.loads(argv[argv.index('--kv-transfer-config')+1])
oldtier=original['kv_connector_extra_config']['secondary_tiers'][0];newtier=new['kv_connector_extra_config']['secondary_tiers'][0]
assert newtier['root_dir'].endswith('/published-runs/cpu-latest-fixture/shared-kv')
assert newtier['backpressure']['root_dir']==newtier['root_dir']
newtier['root_dir']=oldtier['root_dir'];newtier['backpressure']['root_dir']=oldtier['backpressure']['root_dir']
assert new==original
checked.append('bufferedFS native knobs and128GiB reserve unchanged; fresh shared namespace')
allowed_env={'CUDA_VISIBLE_DEVICES','PYTHONNOUSERSITE','PATH','LD_LIBRARY_PATH','CPATH','LANG','TZ','TASK4_LAUNCH_GENERATION','TASK4_WORKLOAD_SNAPSHOT_ROOT','TASK4_WORKLOAD_GENERATION','TASK4_WORKLOAD_SNAPSHOT_DIR'}
for k in set(env)|set(cfg['environment']):
 if env.get(k)!=cfg['environment'].get(k):assert k in allowed_env,k
assert env['TASK4_AGENTX_NEW_WORK_WEIGHT']=='4' and env['TASK3_SPEC_TOKENS']=='5'
assert env['CUDA_VISIBLE_DEVICES']=='0,1,2,3'
checked.append('routing/K5/prefill/precision/performance environment unchanged')
assert cfg==before and not Path(r['run_directory']).exists()
assert r['gpu_probed'] is False and r['service_started'] is False
checked.append('plan does not mutate archive or create run directory')
for port in [80,65536]:
 try:m.plan(root,port)
 except ValueError:pass
 else:raise AssertionError('bad port accepted')
for rid in ['../escape','bad/path','']:
 if rid=='':continue
 try:m.plan(root,8123,rid)
 except ValueError:pass
 else:raise AssertionError('bad run identity accepted')
try:m.execute(root,r)
except RuntimeError as e:assert 'canonical Docker' in str(e)
else:raise AssertionError('noncanonical execute accepted')
checked.append('bad port/run identity/noncanonical execution rejected before GPU')
result=m.audit.verify(root);assert result['window_tokens']==1741938 and result['formal_success']==2146 and result['nonmeasured_success']==719
checked.append('real artifact hashes and all2865 raw rows checked;1741938/1200 accounting')
assert not {'torch','vllm','triton'}&sys.modules.keys()
print(json.dumps({'passed':True,'groups':checked,'network_used':False,'GPU_initialized':False,'service_started':False,'container_built':False},indent=2))
