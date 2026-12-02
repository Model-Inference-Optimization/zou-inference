"""Apply only original cache/router/scheduler to an exact reviewed model config."""
import argparse,copy,importlib.util,json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contracts import HERE,W,T,PACKAGE,verify_base,sha,require
GIB=1<<30
PACKET=W/'ep-packet-dbo-v4'
PACKET_SHA='aad3e5e98e2b3b4a5f8fe4f6e495c92f63fca2b1ea3a0b80b83452c741219542'
PACKET_COMPAT_SHA='a66d3f340f0ac7a5da7ffa3416708db64ff6104020e59e77128e9316c06b7e2d'

def config_hash(cfg):return __import__('hashlib').sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def validate_config(cfg,pins):
 require(re.fullmatch(r'agentx-2000-[A-Za-z0-9_-]+',cfg['id'])is not None,'Fresh explicit performance cache run')
 a=cfg['argv'];e=cfg['environment']
 require(cfg['gpu_ids']==[0,1,2,3]and e['CUDA_VISIBLE_DEVICES']=='0,1,2,3','Own physical0123 only')
 require(a[a.index('--worker-extension-cls')+1]==pins['worker']and a[1]==pins['entry'],'Actual base worker/entry; never fake native identity')
 require(e[pins['manifest_env']]==pins['manifest_sha256'],'Actual performance child package optin')
 require(not any(k.startswith('TASK3_')for k in e),'Do not restore legacy TASK3 math bootstrap')
 require('--enable-dbo'in a and '--enable-expert-parallel'in a and e.get('VLLM_DBO_COMM_SMS')=='0','Reviewed exact DBO EP physical SM regime')
 require(a[a.index('--max-num-seqs')+1]=='32'and a[a.index('--max-num-batched-tokens')+1]=='8576','Original32/8576 regime')
 require(json.loads(a[a.index('--speculative-config')+1])['num_speculative_tokens']==5,'OriginalK5 profile')
 return cfg

def apply_cache(basecfg,basepins):
 verify_base(basepins);validate_config(basecfg,basepins)
 cfg=copy.deepcopy(basecfg);pins=copy.deepcopy(basepins);a=cfg['argv'];e=cfg['environment'];run=cfg['id']
 for option in('--scheduler-cls','--kv-transfer-config','--prefill-schedule-interval','--profiler-config'):require(option not in a,'Base already owns cache/scheduler option '+option)
 prior=json.loads((HERE/'prior-cache-config.json').read_text());kv=prior['kv'];tier,=kv['kv_connector_extra_config']['secondary_tiers']
 root=W/'tmpfs'/run/'shared-kv';tier['root_dir']=str(root);tier['backpressure'].update(root_dir=str(root),run_id=run)
 require(tier['backpressure']['file_cap_bytes']==364*GIB and tier['backpressure']['min_free_bytes']==16*GIB,'Original364/16GiB budget')
 prof=prior['profiler'];prof['torch_profiler_dir']=str(T/'results'/run/'profiles');require(prof['capture_torch_profiler']is False,'No automatic profiler activation')
 a[1]=str(PACKAGE/'entry.py');a+=['--scheduler-cls','task4_agentx_remaining_prefill.RemainingReadyKVPrefillScheduler','--prefill-schedule-interval','8','--kv-transfer-config',json.dumps(kv,separators=(',',':')),'--profiler-config',json.dumps(prof,separators=(',',':'))]
 snapshot=T/'results'/run/'workload-snapshots';e['PYTHONPATH']=str(PACKAGE)+':'+e['PYTHONPATH']
 e.update(TASK4_NATIVE_CACHE='1',TASK4_NATIVE_CACHE_SHA256=sha(HERE/'manifest.json'),TASK4_CACHE_BASEPINS=json.dumps(pins,sort_keys=True,separators=(',',':')),TASK4_WORKLOAD_ROUTER='1',TASK4_PREFIX_AFFINITY='0',TASK4_WORKLOAD_REQUEST_EVENTS='1',TASK4_AGENTX_RECOMPUTE_COST='1',TASK4_AGENTX_NEW_WORK_WEIGHT='4',TASK4_WORKLOAD_GENERATION=run,TASK4_WORKLOAD_SNAPSHOT_DIR=str(snapshot/run))
 cfg['tmpfs_candidate']=dict(root=str(root),mount_gib=384,file_cap_gib=364,parent_id=basecfg['id'],GPU_qualified=False,model_qualified=False,formal_score=None,semantics='Original cache/router/scheduler; actual base mathematical providers retained')
 cfg['provenance']['performance_cache']=dict(base_config_sha256=config_hash(basecfg),basepins=pins,worker_unchanged=pins['worker'],actual_base_compatibility_first=True,math_init_owned_by_base=True,formal_eligible=False)
 return cfg

def packet_pins(source_pins):
 require(source_pins.get(str(PACKET/'manifest.json'))==PACKET_SHA,'Original packet verify closure required, not an empty declaration')
 return dict(package=str(PACKET),manifest_sha256=PACKET_SHA,manifest_env='TASK4_PACKET_DBO_SHA256',worker='packetdbo.worker.PacketDBOWorker',entry=str(PACKET/'entry.py'),compat=str(PACKET/'config_compat.py'),compat_sha256=PACKET_COMPAT_SHA,source_pins=dict(source_pins))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base-config',type=Path);p.add_argument('--basepins',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
 if a.base_config is None:print(json.dumps(dict(applied=False,GPU_used=False,network=False,requires='Exact reviewed basecfg+basepins, no mount/launch')));return
 require(a.basepins is not None and a.output is not None,'Explicit basepins/output')
 cfg=apply_cache(json.loads(a.base_config.read_text()),json.loads(a.basepins.read_text()))
 with a.output.open('x')as f:json.dump(cfg,f,indent=2)
if __name__=='__main__':main()
