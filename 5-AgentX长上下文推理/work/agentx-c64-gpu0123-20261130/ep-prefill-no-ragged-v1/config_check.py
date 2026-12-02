"""Source-only exact no-ragged settings, receipts, origins and early hook."""
import argparse,importlib.machinery,json,sys
from pathlib import Path
from raggedoff.contracts import W,PARENT,BASE,TILED,RAGGED,PACKAGE,WORKER,verify,sha,load,require,composition_receipt
import build_config
KEYS=('TASK4_STABLE_CUTOFF_GATE','TASK4_STABLE_DECODE_GATE','TASK4_EP_DIAG_FC1_GATE','TASK4_MOE_ADMISSION_RECEIPT','TASK4_TILED_DECODE_GATE','TASK4_PREFILL_TILED_GATE')
def origin(module,paths):
 search=[str(p)for p in paths];parts=module.split('.')
 for i in range(len(parts)):
  name='.'.join(parts[:i+1]);spec=importlib.machinery.PathFinder.find_spec(name,search);require(spec is not None,'Actual module missing '+name)
  if i<len(parts)-1:require(spec.submodule_search_locations is not None,'Expected package '+name);search=list(spec.submodule_search_locations)
 return Path(spec.origin).resolve()
def check(config):
 c=json.loads(config.read_text());e=c['environment'];a=c['argv'];require(c==build_config.build(c['id'],*[Path(e[k])for k in KEYS]),'Exact no-ragged source-generated config')
 locks=verify(e['TASK4_PREFILL_NO_RAGGED_SHA256']);paths=[Path(x)for x in e['PYTHONPATH'].split(':')if x]
 wanted={'raggedoff.worker':PACKAGE/'raggedoff/worker.py','prefilltiled.runtime':PARENT/'prefilltiled/runtime.py','nativedbo.worker':BASE/'nativedbo/worker.py','tileddecode.runtime':TILED/'tileddecode/runtime.py','raggeddbo.runtime':RAGGED/'raggeddbo/runtime.py','epdiag.integration':W/'ep-native-deterministic-v2/epdiag/integration.py','fc1det.integration':W/'ep-deterministic-regquant-v1/fc1det/integration.py','moestream.runtime':W/'ep-moe-stream-v1/moestream/runtime.py'};observed={}
 for name,path in wanted.items():
  actual=origin(name,paths);require(actual==path.resolve(),'Actual no-ragged namespace collision '+name);observed[name]=dict(path=str(actual),sha256=sha(actual))
 require(a[1]==str(PACKAGE/'entry.py')and a[a.index('--worker-extension-cls')+1]==WORKER and e.get('VLLM_DBO_COMM_SMS')=='0'and e.get('TASK4_MOE_STREAMS')=='1','Exact native worker/SM/MoE settings')
 require(not any(k in e for k in('TASK4_NATIVE_RAGGED','TASK4_NATIVE_RAGGED_SHA256','TASK4_NATIVE_PV','TASK4_ATTENTION_NATIVE_LOAD','TASK4_PACKET_DBO')),'Explicit no-ragged/PV/packet config')
 from raggedoff import config_compat
 source=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm/config/vllm.py');config_compat.patch(source.read_text())
 composition=composition_receipt(e['TASK4_PREFILL_TILED_GATE'],e['TASK4_PREFILL_TILED_GATE_SHA256'])
 decoded=load('_raggedoff_actual_decode_receipt',TILED/'tileddecode/contracts.py').receipt(e['TASK4_TILED_DECODE_GATE'],e['TASK4_TILED_DECODE_GATE_SHA256'])
 load('_raggedoff_actual_fc1_receipt',TILED/'tileddecode/fc1_receipt.py').validate_fc1(json.loads(Path(e['TASK4_EP_DIAG_FC1_GATE']).read_text()))
 admission=load('_raggedoff_actual_admission',W/'ep-moe-stream-v1/moestream/runtime.py').pin_receipt(e['TASK4_MOE_ADMISSION_RECEIPT'],e['TASK4_MOE_ADMISSION_SHA256'])
 require(not any(n=='vllm'or n.startswith('vllm.')for n in sys.modules),'No vLLM/CUDA in CPU checker')
 return dict(passed=True,CPU_source_only=True,GPU_used=False,network=False,actual_VllmConfig_instantiated=False,sources=locks,namespace_origins=observed,composition_receipt=composition,decode_receipt=decoded,admission_receipt=admission,ragged=False,native_zeroquery_unchanged=True,formal_eligible=False)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpu-config-check',action='store_true');p.add_argument('--config',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
 if not a.cpu_config_check:print(json.dumps(dict(check=False,GPU_used=False,network=False,vllm_imported=False)))
 else:
  require(a.config is not None,'Explicit config');v=check(a.config.resolve())
  if a.output:
   require(a.output.parent.resolve()==W/'configs'and a.output.name.endswith('.cpu-check.json'),'Own fresh CPU receipt')
   with a.output.open('x')as f:json.dump(v,f,indent=2)
  print(json.dumps(v,indent=2))
