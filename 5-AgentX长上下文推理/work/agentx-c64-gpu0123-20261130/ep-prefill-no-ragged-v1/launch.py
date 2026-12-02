"""Delegate immutable prefillV3 launcher; exact child source locks, no stops."""
import argparse,importlib.util,json,sys
from pathlib import Path
from raggedoff.contracts import PARENT,verify,require
import build_config
def launch(config,execute):
 cfg=json.loads(config.read_text());e=cfg['environment']
 def build(run):return build_config.build(run,*[Path(e[k])for k in('TASK4_STABLE_CUTOFF_GATE','TASK4_STABLE_DECODE_GATE','TASK4_EP_DIAG_FC1_GATE','TASK4_MOE_ADMISSION_RECEIPT','TASK4_TILED_DECODE_GATE','TASK4_PREFILL_TILED_GATE')])
 require(cfg==build(cfg['id']),'Exact no-ragged source config')
 if not execute:return dict(execute=False,network=False,GPU_used=False,stop_processes=False)
 saved=sys.modules.get('build_config');prior=list(sys.path)
 try:
  sys.path.insert(0,str(PARENT));spec=importlib.util.spec_from_file_location('build_config',PARENT/'build_config.py');b=importlib.util.module_from_spec(spec);sys.modules['build_config']=b;spec.loader.exec_module(b)
  spec=importlib.util.spec_from_file_location('_raggedoff_prefill_launcher',PARENT/'launch.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 finally:
  sys.path[:]=prior
  if saved is None:sys.modules.pop('build_config',None)
  else:sys.modules['build_config']=saved
 m.build_config.build=lambda run,*args:build(run);original=m.verify
 def locks(expected=None):return original(expected)|verify(e['TASK4_PREFILL_NO_RAGGED_SHA256'])
 m.verify=locks;return m.launch(config,True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--config',type=Path);a=p.parse_args()
 print(json.dumps(launch(a.config.resolve(),a.run)if a.config else dict(execute=False,network=False,GPU_used=False,stop_processes=False),indent=2))
