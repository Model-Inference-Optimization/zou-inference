"""Prepare a new config only when root explicitly runs this on the server.
No service start, no GPU query/allocation, no modification of existing config.
"""
from pathlib import Path
import argparse,copy,datetime,json,hashlib,ast
p=argparse.ArgumentParser();p.add_argument('--id',required=True);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
R=a.root.resolve();ID=a.id
assert R.name=='syn-c64-gpu0123-20261127' and ID.startswith('humming-') and '/' not in ID
P=R/'runtime/patches/c64_humming';START=R/'runtime/humming_startup'
assert P.is_dir() and (START/'sitecustomize.py').is_file()
c=json.loads((R/'configs/cohort30s-001.json').read_text());c['id']=ID;c['created_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();c['log']=str(R/'results'/ID/'service.log')
argv=c['argv']
def setarg(flag,value):argv[argv.index(flag)+1]=value
setarg('--moe-backend','humming');setarg('--worker-extension-cls','c64_humming.extension.HummingWorkerExtension');setarg('--scheduler-cls','c64_humming.scheduler.HummingCohortScheduler')
# Humming defaults may beBF16; explicitMXFP8 locks intended math/tuning input.
assert '--quantization-config' not in argv
argv.extend(['--quantization-config','{"moe":{"activation":"mxfp8"}}'])
prof=json.loads(argv[argv.index('--profiler-config')+1]);prof['torch_profiler_dir']=str(R/'results'/ID/'profiles');setarg('--profiler-config',json.dumps(prof))
# Drop inheritedTASK3 entirely. Whitelist ONLY independent sparse/DBO/scheduler flags.
e={k:v for k,v in c['environment'].items() if not k.startswith(('TASK3_','TASK4_','PYTHONPATH','PYTHONPYCACHEPREFIX'))}
e.update({'CUDA_VISIBLE_DEVICES':'0,1,2,3','TASK4_RUNTIME':'0','PYTHONDONTWRITEBYTECODE':'1',
 'SYN_HUMMING_STARTUP':'1','PYTHONPATH':str(START)+':'+str(R/'runtime/patches'),
 'TASK3_DBO_ALIGN_TOKEN_MAPS':'1','TASK3_RAGGED_PIPELINE':'1','TASK3_MIXED_DBO_CONSENSUS':'1',
 'TASK3_SPARSE_ZERO_QUERY_NIGHTLY':'1','TASK3_SPEC_ADAPTIVE_VERIFICATION':'0',
 'TASK3_PHASE_COORD':'1','TASK3_PHASE_RUN_DIR':str(R/'runtime/cache'/ID/'phase'),
 'TASK3_PHASE_TIMEOUT_MS':'25','TASK3_PHASE_POLICY':'wall_cohort',
 'TASK3_PHASE_MAX_WAIT_MS':'10000','TASK3_PHASE_MAX_DELAY_STEPS':'2',
 'SYN_COHORT_MAX_WAIT_MS':'30000','TMPDIR':str(R/'t'/ID[:20]),
 'NCCL_PROTO':'Simple','NCCL_MIN_NCHANNELS':'8','NCCL_MAX_NCHANNELS':'8'})
for key,value in list(e.items()):
 if isinstance(value,str) and '/cohort30s-001/' in value:e[key]=value.replace('/cohort30s-001/','/'+ID+'/')
# Native vllm binary; no baseline wrapperPATH entries.
venv=str(Path(argv[0]).parent)
e['PATH']=venv+':/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin'
c['environment']=e;c['changes']=['NativeHummingMXFP4/MXFP8;originalcheckpointandclamp10;FP8KV unchanged','Attentionq5varlen/capacity,30scohort,seq32budget8576andtwo-laneragged retained as independent isolated candidate','NoB12Xpacket/FC1/fulltile-prefill/gatherworkspace overlays; nativeHumming differs in math and transport','Qualification pending; no score or accuracy claim']
c.pop('reference_pid',None);c['gpu_ids']=[0,1,2,3]
c['benchmark_contract']={'profile':'synthetic-v1','concurrency':64,'window_seconds':120,'input_tokens':4100,'output_tokens':1024,'cached_tokens':0}
(R/'results'/ID).mkdir(exist_ok=False);(R/'t'/ID[:20]).mkdir(parents=True,exist_ok=False)
p=R/'configs'/(ID+'.json')
with p.open('x') as f:json.dump(c,f,indent=2)
print(json.dumps({'config':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'service_started':False,'GPU_executed':False}))
