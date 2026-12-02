"""Reuse exact-owned nativeDBOv5 launcher, add only child source locks."""
import argparse,importlib.util,json,sys
from pathlib import Path
from pvchild.contracts import PARENT,verify,require
import build_config
def launch(config,execute):
 cfg=json.loads(config.read_text());e=cfg['environment']
 def build(run):return build_config.build(run,Path(e['TASK4_STABLE_CUTOFF_GATE']),Path(e['TASK4_STABLE_DECODE_GATE']),Path(e['TASK4_EP_DIAG_FC1_GATE']),Path(e['TASK4_MOE_ADMISSION_RECEIPT']))
 require(cfg==build(cfg['id']),'Exact nativePV config')
 if not execute:return dict(execute=False,network=False,GPU_used=False,stop_processes=False)
 saved=sys.modules.get('build_config');prior=list(sys.path)
 try:
  sys.path.insert(0,str(PARENT));sp=importlib.util.spec_from_file_location('build_config',PARENT/'build_config.py');pb=importlib.util.module_from_spec(sp);sys.modules['build_config']=pb;sp.loader.exec_module(pb)
  sp=importlib.util.spec_from_file_location('_pv_native_launcher',PARENT/'launch.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
 finally:
  sys.path[:]=prior
  if saved is None:sys.modules.pop('build_config',None)
  else:sys.modules['build_config']=saved
 m.build_config.build=lambda run,*args:build(run);original=m.verify
 def locks(expected=None):return original(expected)|verify(e['TASK4_NATIVE_PV_SHA256'])
 m.verify=locks;return m.launch(config,True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--config',type=Path);a=p.parse_args()
 print(json.dumps(launch(a.config.resolve(),a.run)if a.config else dict(execute=False,network=False,GPU_used=False,stop_processes=False),indent=2))
