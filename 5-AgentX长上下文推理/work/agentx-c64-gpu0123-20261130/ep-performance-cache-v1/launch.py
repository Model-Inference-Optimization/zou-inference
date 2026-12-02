"""Root-only original clean launcher for the exact reviewed wrapped base config."""
import argparse,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contracts import W,verify,verify_base,sha,require
from wrapper import apply_cache
NATIVE=W/'ep-native-deterministic-v2'
def launch(config,base_config,basepins,execute):
 cfg=json.loads(config.read_text());base=json.loads(base_config.read_text());pins=json.loads(basepins.read_text())
 require(cfg==apply_cache(base,pins),'Exact wrapped baseconfig/cache binding')
 if not execute:return dict(execute=False,GPU_used=False,network=False,mount_executed=False,stop_processes=False)
 locks=verify(cfg['environment']['TASK4_NATIVE_CACHE_SHA256'])|verify_base(pins)
 import modules
 modules.install()
 import task4_agentx_tmpfs_guard as guard
 owner=guard.read_owner(cfg['tmpfs_candidate']['root'],cfg['id']);require(owner['config_sha256']==sha(config)and owner['mount_bytes']==384*(1<<30)and owner['file_cap_bytes']==364*(1<<30),'Actual new private owner/config384/364 required')
 locks[str(base_config.resolve())]=sha(base_config);locks[str(basepins.resolve())]=sha(basepins)
 saved=sys.modules.get('build_config');prior=list(sys.path)
 try:
  sys.path.insert(0,str(NATIVE));s=importlib.util.spec_from_file_location('build_config',NATIVE/'build_config.py');b=importlib.util.module_from_spec(s);sys.modules['build_config']=b;s.loader.exec_module(b)
  s=importlib.util.spec_from_file_location('_performance_cache_original_launcher',NATIVE/'launch.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 finally:
  sys.path[:]=prior
  if saved is None:sys.modules.pop('build_config',None)
  else:sys.modules['build_config']=saved
 def build(run):require(run==cfg['id'],'Exact original runID');return cfg
 m.make_config=build;m.verify_package=lambda:dict(locks)
 return m.launch(config,True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path);p.add_argument('--base-config',type=Path);p.add_argument('--basepins',type=Path);p.add_argument('--run',action='store_true');a=p.parse_args()
 if a.config is None:print(json.dumps(dict(execute=False,GPU_used=False,network=False,stop_processes=False,mount_executed=False)))
 else:
  require(a.base_config is not None and a.basepins is not None,'Exact baseconfig+pins required');print(json.dumps(launch(a.config.resolve(),a.base_config.resolve(),a.basepins.resolve(),a.run),indent=2))
