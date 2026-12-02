"""Immutable prefillV3 ancestry; a fresh child omits only ragged installation."""
from hashlib import sha256
import importlib.util,json,os,sys
from pathlib import Path
W=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130');RESULTS=W.parents[1]/'results'
PARENT=W/'ep-prefill-tiled-v3';PACKAGE=W/'ep-prefill-no-ragged-v1'
BASE=W/'ep-native-dbo-v5';TILED=W/'ep-native-dbo-tiled-v4';RAGGED=W/'ep-native-ragged-v1'
WORKER='raggedoff.worker.PrefillNoRaggedWorker'
PARENT_SHA='e33e41e46adfc17588438f5532287110df69f6cb7b8d133d668dba580221e2ec'
WORKER_SHA='88857be0d77453ba41ded639777af8b80df151e88c173ca39eef97b70fac7b13'
def sha(path):return sha256(Path(path).read_bytes()).hexdigest()
def require(ok,msg):
 if not ok:raise RuntimeError(msg)
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def package(root,want):
 manifest=root/'manifest.json';require(sha(manifest)==want,'Exact source package '+str(root));out={str(manifest):want}
 for rel,h in json.loads(manifest.read_text())['files'].items():
  p=root/rel;require(not p.is_symlink()and sha(p)==h,'Source drift '+str(p));out[str(p)]=h
 return out
def verify(own=None):
 locks=package(PARENT,PARENT_SHA)|package(PACKAGE,own or os.environ['TASK4_PREFILL_NO_RAGGED_SHA256'])
 locks.update(load('_raggedoff_original_prefill_contracts',PARENT/'prefilltiled/contracts.py').verify(PARENT_SHA))
 require(sha(PARENT/'prefilltiled/worker.py')==WORKER_SHA,'Original prefill worker source');return locks
def parent_builder():
 prior=list(sys.path)
 try:
  sys.path.insert(0,str(PARENT));m=load('_raggedoff_original_prefill_build',PARENT/'build_config.py')
  require(Path(sys.modules['prefilltiled.contracts'].__file__).resolve()==(PARENT/'prefilltiled/contracts.py').resolve(),'Actual prefillV3 builder namespace');return m
 finally:sys.path[:]=prior
def composition_receipt(path,want=None):return load('_raggedoff_original_composition',PARENT/'prefilltiled/contracts.py').composition_receipt(path,want)
