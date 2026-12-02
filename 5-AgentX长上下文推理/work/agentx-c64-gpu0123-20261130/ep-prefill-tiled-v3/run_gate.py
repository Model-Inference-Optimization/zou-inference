"""Original ragged/decode gate plus allrank prefill sticky status and activation."""
import argparse,json,types,sys
from pathlib import Path
from prefilltiled.contracts import W,BASE,RAGGED,TILED,PARENT,PACKAGE,WORKER,verify,composition_receipt,sha,require
import build_config

def run(directory,fixture):
 summary=dict(passed=False,formal_eligible=False,raw_retained=True,thresholds_relaxed=False)
 try:
  cfg=json.loads((directory/'effective-config.json').read_text());e=cfg['environment']
  def build(run,*args):return build_config.build(run,*[Path(e[k])for k in('TASK4_STABLE_CUTOFF_GATE','TASK4_STABLE_DECODE_GATE','TASK4_EP_DIAG_FC1_GATE','TASK4_MOE_ADMISSION_RECEIPT','TASK4_TILED_DECODE_GATE','TASK4_PREFILL_TILED_GATE')])
  require(cfg==build(directory.name),'Exact new prefill configuration')
  gate=composition_receipt(e['TASK4_PREFILL_TILED_GATE'],e['TASK4_PREFILL_TILED_GATE_SHA256'])
  def locks(own=None):return verify(own)|{gate['path']:gate['sha256']}
  raw=(PARENT/'run_gate.py').read_text();old='TASK4_RAGGED_TILED_SHA256';new='TASK4_PREFILL_TILED_SHA256';require(raw.count(old)==2,'Exact two original controller optin anchors')
  changed=raw.replace(old,new);require(changed.replace(new,old)==raw,'Only controller sourceoptin literal changed')
  prior=list(sys.path)
  try:
   sys.path[:0]=list(map(str,(PARENT,RAGGED,TILED,BASE)))
   module=types.ModuleType('_prefill_original_ragged_tiled_gate');module.__file__=str(PARENT/'run_gate.py');exec(compile(changed,module.__file__,'exec'),module.__dict__)
   module.PACKAGE=PACKAGE;module.WORKER=WORKER;module.verify=locks;module.build_config=types.SimpleNamespace(build=build)
   previous=module.checked_tiled;stages={}
   def checked(row,d):
    previous(row,d);s=row['tiled_prefill'];require(s['active']and s['qualification_status_ok']and s['guards']and s['error_code']==0 and not s['failures']and s['rank']==row['rank']and s['generation']==d.name and s['max_width']==65536 and s['flat_count_arena'],'All4actual prefill sticky error/guard/identity')
   module.checked_tiled=checked
   # Existing parent gate serializes actual initial/final status artifacts.
   module.run(directory,fixture)
  finally:sys.path[:]=prior
  initial=[json.loads((directory/'dbo-status-initial'/f'rank{r}.json').read_text())for r in range(4)]
  final=[json.loads((directory/'dbo-status-output2'/f'rank{r}.json').read_text())for r in range(4)]
  deltas={str(r):final[r]['tiled_prefill']['calls']-initial[r]['tiled_prefill']['calls']for r in range(4)}
  require(all(n>=0 for n in deltas.values())and sum(deltas.values())>0,'Actual prefill callback calls must advance; zero-query ranks may have no prefill')
  summary.update(passed=True,complete=True,original_ragged_tiled16=True,all4_prefill_status=True,prefill_calls_delta=deltas,composition_receipt=gate,long_output1024_qualified=False,prefix_qualified=False)
  with(directory/'prefill-tiled-controller-complete.json').open('x')as f:json.dump(summary,f,indent=2)
 except BaseException as error:
  summary.update(error_type=type(error).__name__,error=str(error))
  with(directory/'prefill-tiled-controller-failure.json').open('x')as f:json.dump(summary,f,indent=2)
  raise
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--service-dir',type=Path);p.add_argument('--fixture',type=Path,default=W/'configs/k6-quality-prompts-20261130T1014.json');a=p.parse_args()
 if not a.run:print(json.dumps(dict(run=False,GPU_used=False,network=False,requests=dict(target=8,output=8),formal_eligible=False)))
 else:require(a.service_dir is not None,'Explicit READY ownedgeneration');run(a.service_dir.resolve(),a.fixture.resolve())
