"""Source-only exact PV and no-split ancestry; no runtime/CUDA imports."""
from pathlib import Path
import hashlib,json,os,sys,importlib.util
ROOT=Path(__file__).resolve().parent
PV=Path("/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130/ep-native-pv-v1")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
 mp=ROOT/'manifest.json'
 if sha(mp)!=os.environ['TASK4_PV4567_SHA256']:raise RuntimeError('Fresh PV manifest optin')
 locks={str(mp):sha(mp)}
 for rel,h in json.loads(mp.read_text())['files'].items():
  p=ROOT/rel
  if p.is_symlink()or sha(p)!=h:raise RuntimeError('Fresh PV source drift '+str(p))
  locks[str(p)]=h
 for p,h in json.loads((ROOT/'parent-nosplit-pins.json').read_text()).items():
  if sha(p)!=h:raise RuntimeError('Parent no-split source drift '+p)
  locks[p]=h
 sys.path.insert(0,str(PV));from pvchild import contracts as original_contracts
 if Path(original_contracts.__file__).resolve()!=PV/'pvchild/contracts.py':raise RuntimeError('Actual immutable PV contracts namespace')
 original_verify=original_contracts.verify
 locks.update(original_verify(os.environ['TASK4_NATIVE_PV_SHA256']))
 for row in json.loads((ROOT/'source-transforms.json').read_text()).values():
  if sha(row['path'])!=row['original_sha256']:raise RuntimeError('Immutable composition ancestor source drift '+row['path'])
  locks[row['path']]=row['original_sha256']
 import device_rebind
 for row in device_rebind.ROWS.values():device_rebind.source(row);locks[row['path']]=row['original_sha256']
 return locks
