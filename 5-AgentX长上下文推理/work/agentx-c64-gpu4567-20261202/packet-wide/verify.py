"""Source-only checks, including original and executed device guard pins."""
from pathlib import Path
import hashlib,json,os
ROOT=Path(__file__).resolve().parent
ANCESTRY=ROOT/'packet-source-ancestry.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
 mp=ROOT/'manifest.json'
 if sha(mp)!=os.environ['TASK4_PACKET4567_SHA256']:raise RuntimeError('Fresh packet manifest optin')
 locks={str(mp):sha(mp)}
 for rel,h in json.loads(mp.read_text())['files'].items():
  p=ROOT/rel
  if p.is_symlink()or sha(p)!=h:raise RuntimeError('Fresh packet source drift '+str(p))
  locks[str(p)]=h
 for path,h in json.loads(ANCESTRY.read_text()).items():
  p=Path(path)
  if p.is_symlink()or sha(p)!=h:raise RuntimeError('Pinned ancestor source drift '+path)
  locks[path]=h
 import device_rebind
 for row in device_rebind.ROWS.values():
  device_rebind.source(row);locks[row["path"]]=row["original_sha256"]
 return locks
