"""Source-only exact PV receipt, native ABI and namespace validation."""
import argparse,importlib.machinery,json,sys
from pathlib import Path
from pvchild.contracts import W,PARENT,PACKAGE,PATCH,SITE,WORKER,verify,load,receipt,sha,require
import build_config
def origin(module,paths):
 search=[str(p)for p in paths];parts=module.split('.')
 for i in range(len(parts)):
  name='.'.join(parts[:i+1]);sp=importlib.machinery.PathFinder.find_spec(name,search);require(sp is not None,'Actual module missing '+name)
  if i<len(parts)-1:require(sp.submodule_search_locations is not None,'Expected package '+name);search=list(sp.submodule_search_locations)
 return Path(sp.origin).resolve()
def check(config):
 c=json.loads(config.read_text());e=c['environment'];a=c['argv'];require(e.get('VLLM_DBO_COMM_SMS')=='0','NativeV5 zeroSM required')
 expected=build_config.build(c['id'],Path(e['TASK4_STABLE_CUTOFF_GATE']),Path(e['TASK4_STABLE_DECODE_GATE']),Path(e['TASK4_EP_DIAG_FC1_GATE']),Path(e['TASK4_MOE_ADMISSION_RECEIPT']))
 require(c==expected,'Actual PV config/builder equality');locks=verify(e['TASK4_NATIVE_PV_SHA256']);paths=[Path(x)for x in e['PYTHONPATH'].split(':')if x]
 wanted={'pvchild.worker':PACKAGE/'pvchild/worker.py','nativedbo.worker':PARENT/'nativedbo/worker.py','task4_attention_second.serving':PATCH/'serving.py','epdiag.integration':W/'ep-native-deterministic-v2/epdiag/integration.py','fc1det.integration':W/'ep-deterministic-regquant-v1/fc1det/integration.py','moestream.runtime':W/'ep-moe-stream-v1/moestream/runtime.py'}
 observed={}
 for name,path in wanted.items():
  got=origin(name,paths);require(got==path.resolve(),'NativePV namespace collision '+name);observed[name]=dict(path=str(got),sha256=sha(got))
 require(a[1]==str(PACKAGE/'entry.py')and a[a.index('--worker-extension-cls')+1]==WORKER,'Exact PV earlyentry/worker')
 from pvchild import config_compat
 source=SITE.parent/'vllm/config/vllm.py';config_compat.patch(source.read_text())
 admission=load('_pv_checked_admission',W/'ep-moe-stream-v1/moestream/runtime.py').pin_receipt(e['TASK4_MOE_ADMISSION_RECEIPT'],e['TASK4_MOE_ADMISSION_SHA256'])
 require(not any(n=='vllm'or n.startswith('vllm.')for n in sys.modules),'No vLLM import in CPU checker')
 return dict(passed=True,CPU_source_only=True,GPU_used=False,network=False,actual_VllmConfig_instantiated=False,native_pv_receipt=receipt(),sources=locks,namespace_origins=observed,admission=admission,formal_eligible=False)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpu-config-check',action='store_true');p.add_argument('--config',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
 if not a.cpu_config_check:print(json.dumps(dict(check=False,GPU_used=False,network=False,vllm_imported=False)))
 else:
  require(a.config is not None,'Explicit config');v=check(a.config.resolve())
  if a.output:
   require(a.output.parent.resolve()==W/'configs'and a.output.name.endswith('.cpu-check.json'),'Own fresh CPU receipt')
   with a.output.open('x')as f:json.dump(v,f,indent=2)
  print(json.dumps(v,indent=2))
