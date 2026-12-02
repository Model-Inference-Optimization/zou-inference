"""Default-inert actual source/receipt/origin check for prefill callback child."""
import argparse,importlib.machinery,json,sys
from pathlib import Path
from prefilltiled.contracts import W,BASE,PARENT,TILED,RAGGED,PACKAGE,WORKER,verify,composition_receipt,load,sha,require
import build_config

def origin(module,paths):
 search=[str(p)for p in paths];parts=module.split('.')
 for i in range(len(parts)):
  name='.'.join(parts[:i+1]);spec=importlib.machinery.PathFinder.find_spec(name,search);require(spec is not None,'Actualmodule missing '+name)
  if i<len(parts)-1:require(spec.submodule_search_locations is not None,'Expectedpackage '+name);search=list(spec.submodule_search_locations)
 return Path(spec.origin).resolve()
def check(config):
 value=json.loads(config.read_text());e=value['environment'];a=value['argv']
 expected=build_config.build(value['id'],*[Path(e[k])for k in('TASK4_STABLE_CUTOFF_GATE','TASK4_STABLE_DECODE_GATE','TASK4_EP_DIAG_FC1_GATE','TASK4_MOE_ADMISSION_RECEIPT','TASK4_TILED_DECODE_GATE','TASK4_PREFILL_TILED_GATE')]);require(value==expected,'Actual receipt/builder exact equality')
 locked=verify(e['TASK4_PREFILL_TILED_SHA256']);gate=composition_receipt(e['TASK4_PREFILL_TILED_GATE'],e['TASK4_PREFILL_TILED_GATE_SHA256'])
 paths=[Path(x)for x in e['PYTHONPATH'].split(':')if x];wanted={'prefilltiled.worker':PACKAGE/'prefilltiled/worker.py','raggeddbo.runtime':RAGGED/'raggeddbo/runtime.py','tileddecode.runtime':TILED/'tileddecode/runtime.py','nativedbo.worker':BASE/'nativedbo/worker.py','epdiag.integration':W/'ep-native-deterministic-v2/epdiag/integration.py','fc1det.integration':W/'ep-deterministic-regquant-v1/fc1det/integration.py','moestream.runtime':W/'ep-moe-stream-v1/moestream/runtime.py'};observed={}
 for name,want in wanted.items():
  actual=origin(name,paths);require(actual==want.resolve(),'Actual namespace collision '+name);observed[name]=dict(path=str(actual),sha256=sha(actual))
 fc1=load('_prefill_checked_fc1',TILED/'tileddecode/fc1_receipt.py');fc1.validate_fc1(json.loads(Path(e['TASK4_EP_DIAG_FC1_GATE']).read_text()))
 admission=load('_prefill_checked_admission',W/'ep-moe-stream-v1/moestream/runtime.py');admission_receipt=admission.pin_receipt(e['TASK4_MOE_ADMISSION_RECEIPT'],e['TASK4_MOE_ADMISSION_SHA256'])
 from prefilltiled import config_compat
 source=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm/config/vllm.py');config_compat.patch(source.read_text())
 require(a[1]==str(PACKAGE/'entry.py')and a[a.index('--worker-extension-cls')+1]==WORKER and e.get('VLLM_DBO_COMM_SMS')=='0','Exact child startup/SMidentity')
 require(not any(n=='vllm'or n.startswith('vllm.')for n in sys.modules),'No vLLMimport in CPUchecker')
 return dict(passed=True,CPU_source_only=True,GPU_used=False,network=False,actual_VllmConfig_instantiated=False,source_files=locked,namespace_origins=observed,composition_receipt=gate,admission_receipt=admission_receipt,formal_eligible=False)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpu-config-check',action='store_true');p.add_argument('--config',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
 if not a.cpu_config_check:print(json.dumps(dict(check=False,GPU_used=False,network=False,vllm_imported=False)))
 else:
  require(a.config is not None,'Explicit config');value=check(a.config.resolve())
  if a.output is not None:
   require(a.output.parent.resolve()==W/'configs'and a.output.name.endswith('.cpu-check.json'),'Own fresh CPU receipt')
   with a.output.open('x')as f:json.dump(value,f,indent=2)
  print(json.dumps(value,indent=2))
