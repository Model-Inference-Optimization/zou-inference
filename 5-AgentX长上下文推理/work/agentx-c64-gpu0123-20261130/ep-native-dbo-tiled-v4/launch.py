"""Reuse exact-owned nativeDBO launcher; only child builder/source locks bind."""
import argparse,importlib.util,json,sys
from pathlib import Path
from tileddecode.contracts import PARENT,verify,sha,require
import build_config


def launch(config,execute):
    cfg=json.loads(config.read_text());e=cfg['environment']
    def build(run):return build_config.build(run,Path(e['TASK4_STABLE_CUTOFF_GATE']),Path(e['TASK4_STABLE_DECODE_GATE']),Path(e['TASK4_EP_DIAG_FC1_GATE']),Path(e['TASK4_MOE_ADMISSION_RECEIPT']),Path(e['TASK4_TILED_DECODE_GATE']))
    require(cfg==build(cfg['id']),'Exacttiledchildconfig')
    if not execute:return dict(execute=False,network=False,GPU_used=False,stop_processes=False)
    saved=sys.modules.get('build_config');prior=list(sys.path)
    try:
        sys.path.insert(0,str(PARENT));sp=importlib.util.spec_from_file_location('build_config',PARENT/'build_config.py');pb=importlib.util.module_from_spec(sp);sys.modules['build_config']=pb;sp.loader.exec_module(pb)
        sp=importlib.util.spec_from_file_location('_tiled_native_dbo_launcher',PARENT/'launch.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    finally:
        sys.path[:]=prior
        if saved is None:sys.modules.pop('build_config',None)
        else:sys.modules['build_config']=saved
    m.build_config.build=lambda run,*args:build(run)
    previous=m.verify
    def locks(expected_manifest=None):
        locked=previous(expected_manifest);locked.update(verify(e['TASK4_TILED_DECODE_SHA256']));locked[str(Path(e['TASK4_TILED_DECODE_GATE']))]=e['TASK4_TILED_DECODE_GATE_SHA256'];return locked
    m.verify=locks
    return m.launch(config,True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--config',type=Path);a=p.parse_args()
    if a.config is None:print(json.dumps(dict(execute=False,network=False,GPU_used=False,stop_processes=False)))
    else:print(json.dumps(launch(a.config.resolve(),a.run),indent=2))
