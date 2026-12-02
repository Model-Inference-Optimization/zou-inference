"""Exact ragged/tiled native V5 ancestry and standalone composition receipt."""
from hashlib import sha256
import importlib.util,json,os
from pathlib import Path
W=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130');RESULTS=W.parents[1]/'results'
BASE=W/'ep-native-dbo-v5';PARENT=W/'ep-native-ragged-tiled-v1';PACKAGE=W/'ep-prefill-tiled-v3';PRIMITIVE=W/'stable-selector-tiled-v2';TILED=W/'ep-native-dbo-tiled-v4';RAGGED=W/'ep-native-ragged-v1'
PARENT_SHA='32de8a8f0328cf99d3a6ba0f1709e3db917f08398c370e55b534cd17a21f042a'
PRIMITIVE_SHA='6cbb1e0632abcc7d22315728c9365dc6c64b51d18a6ae239fc15d51eb101069c'
KERNEL_SHA='058f12f4465e30acdfa182f29418e36d2d24df7982f36d96c213cb79e43a0c7c'
WORKER='prefilltiled.worker.PrefillTiledWorker'
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
 if not ok:raise RuntimeError(msg)
def load(name,path):
 sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def package(root,want):
 mp=root/'manifest.json';require(sha(mp)==want,'Exact package '+str(root));out={str(mp):want}
 for rel,h in json.loads(mp.read_text())['files'].items():
  p=root/rel;require(not p.is_symlink()and sha(p)==h,'Source drift '+str(p));out[str(p)]=h
 return out
def verify(own=None):
 locked=package(PARENT,PARENT_SHA)|package(PRIMITIVE,PRIMITIVE_SHA)
 locked.update(load('_prefill_exact_parent_contracts',PARENT/'raggedtiled/contracts.py').verify(PARENT_SHA))
 locked.update(package(PACKAGE,own or os.environ['TASK4_PREFILL_TILED_SHA256']));return locked

def validate_composition(value):
 require(value.get('passed')is True and value.get('complete')is True and value.get('formal_eligible')is False and value.get('service_modified')is False,'Passed standalone prefill composition receipt required')
 require(value.get('physical_gpus')==[0]and value.get('kernel_sha256')==KERNEL_SHA,'Actual composition kernel/GPU identity')
 require(value.get('runtime_sha256')==sha(PACKAGE/'prefilltiled/runtime.py'),'Exact runtime callback source receipt')
 rows=value.get('cases',[]);require(len(rows)==35 and all(x.get('passed')is True for x in rows),'All35 composition controls required')
 require({(x.get('width'),x.get('mode'))for x in rows if x.get('kind')=='normal'}=={(w,m)for w in(513,1025,4097,32769,65535,65536)for m in('random','ties','zero','neginf','posinf')},'All nonpower/power width modes')
 require(all(x.get('native_once')and x.get('exact_parent')and x.get('exact_oracle')and x.get('guards')and x.get('poison')and x.get('repeats')==3 for x in rows if x.get('kind')=='normal'),'Nativeonce/oracle/guard/poison receipt')
 require({(x.get('extent'),x.get('start'))for x in rows if x.get('kind')=='stale_short'}=={(0,0),(1,0),(1,17),(511,7)}and sum(x.get('kind')=='private_graph'for x in rows)==1,'Shortpadding and private dynamic graph controls')
 require(value.get('private_graphs_changed_widths')is True,'Distinct private dynamic-width graph check required');return True

def composition_receipt(path,want=None):
 p=Path(path);require(p.is_absolute()and not p.is_symlink()and p.resolve().is_relative_to(RESULTS),'Own actual prefill composition receipt')
 h=sha(p);require(want is None or want==h,'Composition receipt drift');validate_composition(json.loads(p.read_text()));return dict(path=str(p),sha256=h,kernel_sha256=KERNEL_SHA)
