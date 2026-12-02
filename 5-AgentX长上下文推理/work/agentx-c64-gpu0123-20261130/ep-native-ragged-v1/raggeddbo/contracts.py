"""Exact child and nativeDBO V5 source identities; no runtime imports."""
from hashlib import sha256
import json,os
from pathlib import Path
W=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130');RESULTS=W.parents[1]/'results'
PARENT=W/'ep-native-dbo-v5';PACKAGE=W/'ep-native-ragged-v1'
PARENT_SHA='45924be96f6aa87567ea1c93ec65f0a0928d2f5dbbdfc3265816a7cb61ee97ec'
SITE=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm')
PINS={'v1/worker/gpu/dp_utils.py':'7e4755b4d6ea47c777dfdd4db1446129bc24872db8e06ad6b18b5a0636eed39f',
 'v1/worker/gpu/ubatch_utils.py':'840dd480c54e18549bcc07e8b7efcf45092640c6457e44166abf9b53405c699b',
 'v1/worker/ubatch_utils.py':'ef5593a6cd2f18e70e47213b0d0b9a0ab084e98d5cfde4c39cc02a493f59851c',
 'v1/worker/gpu/model_runner.py':'3d5b41570da45f995ab8f748bf5b650e1dc8599f7a453547d5bb8a0c3f26f004',
 'v1/worker/gpu/cudagraph_utils.py':'ff3e61e2a309cf900bd7b07e736614f64715b5de2608b2b558513e7916b3f548'}
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
 if not ok:raise RuntimeError(msg)
def package(root,want):
 mp=root/'manifest.json';require(sha(mp)==want,'Exact package '+str(root));out={str(mp):want}
 for rel,h in json.loads(mp.read_text())['files'].items():
  p=root/rel;require(not p.is_symlink()and sha(p)==h,'Source drift '+str(p));out[str(p)]=h
 return out
def verify(own=None):
 locks=package(PARENT,PARENT_SHA)|package(PACKAGE,own or os.environ['TASK4_NATIVE_RAGGED_SHA256'])
 for rel,want in PINS.items():
  p=SITE/rel;require(sha(p)==want,'Native ragged ABI drift '+rel);locks[str(p)]=want
 return locks
