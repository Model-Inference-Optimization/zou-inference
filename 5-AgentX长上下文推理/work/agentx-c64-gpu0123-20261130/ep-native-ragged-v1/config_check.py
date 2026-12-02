"""Explicit CPU-only source/receipt/module-origin check; no vLLM import."""
import argparse,importlib.machinery,importlib.util,json,sys
from pathlib import Path
from raggeddbo.contracts import W,PARENT,PACKAGE,verify,sha,require
import build_config

def origin(module,paths):
 search=[str(p)for p in paths]
 for index,part in enumerate(module.split('.')):
  name='.'.join(module.split('.')[:index+1]);spec=importlib.machinery.PathFinder.find_spec(name,search)
  require(spec is not None,'Actual module missing '+name)
  if index<len(module.split('.'))-1:require(spec.submodule_search_locations is not None,'Expected package '+name);search=list(spec.submodule_search_locations)
 return Path(spec.origin).resolve()

def check(config):
 cfg=json.loads(config.read_text());e=cfg['environment'];a=cfg['argv'];require(e.get('VLLM_DBO_COMM_SMS')=='0','Exact physical SM contract')
 expected=build_config.build(cfg['id'],Path(e['TASK4_STABLE_CUTOFF_GATE']),Path(e['TASK4_STABLE_DECODE_GATE']),Path(e['TASK4_EP_DIAG_FC1_GATE']),Path(e['TASK4_MOE_ADMISSION_RECEIPT']))
 require(cfg==expected,'Actual builder/receipt equality');locks=verify(e['TASK4_NATIVE_RAGGED_SHA256'])
 # Parent locks include real original validators, FC1/admission receipt IDs and source.
 sp=importlib.util.spec_from_file_location('_ragged_exact_native_contracts',PARENT/'nativedbo/contracts.py');pc=importlib.util.module_from_spec(sp);sp.loader.exec_module(pc);locks.update(pc.verify(e['TASK4_NATIVE_DBO_SHA256']))
 paths=[Path(x)for x in e['PYTHONPATH'].split(':')if x]
 wanted={'raggeddbo.worker':PACKAGE/'raggeddbo/worker.py','nativedbo.worker':PARENT/'nativedbo/worker.py','epdiag.integration':W/'ep-native-deterministic-v2/epdiag/integration.py','fc1det.integration':W/'ep-deterministic-regquant-v1/fc1det/integration.py','moestream.runtime':W/'ep-moe-stream-v1/moestream/runtime.py'}
 observed={}
 for name,want in wanted.items():
  got=origin(name,paths);require(got==want.resolve(),'Actual namespace collision '+name);observed[name]=dict(path=str(got),sha256=sha(got))
 sp=importlib.util.spec_from_file_location('_ragged_actual_admission',W/'ep-moe-stream-v1/moestream/runtime.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);admission=m.pin_receipt(e['TASK4_MOE_ADMISSION_RECEIPT'],e['TASK4_MOE_ADMISSION_SHA256'])
 from raggeddbo import config_compat
 config_source=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm/config/vllm.py')
 config_compat.patch(config_source.read_text());require(a[1]==str(PACKAGE/'entry.py')and a[a.index('--worker-extension-cls')+1]=='raggeddbo.worker.RaggedDBOWorker','Exact early entry/worker')
 require(not any(k=='vllm'or k.startswith('vllm.')for k in sys.modules),'CPU checker must not import vLLM')
 return dict(passed=True,CPU_only=True,vllm_imported=False,GPU_used=False,network=False,actual_VllmConfig_instantiated=False,config_sha256=sha(config),origins=observed,source_files=locks,admission=admission)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpu-config-check',action='store_true');p.add_argument('--config',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
 if not a.cpu_config_check:print(json.dumps(dict(check=False,GPU_used=False,network=False,vllm_imported=False)))
 else:
  require(a.config is not None,'Explicit config required');result=check(a.config.resolve())
  if a.output is not None:
   require(a.output.parent.resolve()==W/'configs'and a.output.name.endswith('.cpu-check.json'),'Own fresh CPU receipt')
   with a.output.open('x')as f:json.dump(result,f,indent=2)
  print(json.dumps(result,indent=2))
