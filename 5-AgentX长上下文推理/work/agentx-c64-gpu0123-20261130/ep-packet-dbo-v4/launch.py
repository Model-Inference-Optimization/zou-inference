"""Reuse reviewed exact-owned native launcher; defaultinert, stops nothing."""
import argparse,importlib.util,json,os,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from packetdbo.contracts import W,PACKAGE,verify,sha,require
import build_config
PARENT=W/'ep-native-deterministic-v2'


def launch(config,execute):
    cfg=json.loads(config.read_text());e=cfg['environment']
    def build(run):return build_config.build(run,Path(e['TASK4_STABLE_CUTOFF_GATE']),Path(e['TASK4_STABLE_DECODE_GATE']),Path(e['TASK4_EP_DIAG_FC1_GATE']),Path(e['TASK4_PACKET_PARENT_ADMISSION_RECEIPT']),Path(e['TASK4_PACKET_OPERATOR_GATE']))
    require(build(cfg['id'])==cfg,'ExactnativeDBOconfig')
    if not execute:return dict(execute=False,GPU_used=False,network=False,stop_processes=False,config=str(config))
    # Parent launcher generic source keeps its exact identity checks, empty0123
    # policy and own-account new-session Popen. Only builder/package locks bind
    # to the reviewed child; source is not rewritten.
    saved=sys.modules.get('build_config');prior=list(sys.path)
    try:
        sys.path.insert(0,str(PARENT));sp=importlib.util.spec_from_file_location('build_config',PARENT/'build_config.py');pb=importlib.util.module_from_spec(sp);sys.modules['build_config']=pb;sp.loader.exec_module(pb)
        sp=importlib.util.spec_from_file_location('_native_dbo_parent_launcher',PARENT/'launch.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    finally:
        sys.path[:]=prior
        if saved is None:sys.modules.pop('build_config',None)
        else:sys.modules['build_config']=saved
    m.make_config=build
    def locks():
        locked=verify(e['TASK4_PACKET_DBO_SHA256'])
        for key in('TASK4_STABLE_CUTOFF_GATE','TASK4_STABLE_DECODE_GATE','TASK4_EP_DIAG_FC1_GATE','TASK4_PACKET_PARENT_ADMISSION_RECEIPT','TASK4_PACKET_OPERATOR_GATE'):
            p=Path(e[key]);locked[str(p)]=sha(p)
        return locked
    m.verify_package=locks
    return m.launch(config,True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--config',type=Path);a=p.parse_args()
    if a.config is None:print(json.dumps(dict(execute=False,GPU_used=False,network=False,stop_processes=False)))
    else:print(json.dumps(launch(a.config.resolve(),a.run),indent=2))
