"""CPU source locks shared by the cache-only wrappers, no fixed model parent."""
from hashlib import sha256
import json,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
W=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130');T=W.parents[1]
PACKAGE=W/'ep-performance-cache-v1'
SITE=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm')
def sha(path):return sha256(Path(path).read_bytes()).hexdigest()
def require(ok,message):
 if not ok:raise RuntimeError(message)
def package(root,want):
 root=Path(root);p=root/'manifest.json';require(sha(p)==want,'Exact actual package '+str(root));locks={str(p):want}
 for rel,h in json.loads(p.read_text())['files'].items():
  q=root/rel;require(q.is_file()and not q.is_symlink()and sha(q)==h,'Actual package source drift '+str(q));locks[str(q)]=h
 return locks
def external():return json.loads((HERE/'external-sources.json').read_text())
def verify_external():
 value=external();locks=dict(value['files'])
 for row in value['modules'].values():locks[row['path']]=row['sha256']
 for rel,want in value['upstream'].items():locks[str(SITE/rel)]=want
 for name,want in locks.items():
  q=Path(name);require(q.is_file()and not q.is_symlink()and sha(q)==want,'Original cache/router source drift '+name)
 return locks
def verify_base(base):
 root=Path(base['package']);require(root.is_absolute()and root.is_relative_to(W),'Actual performance child under own work')
 locks=package(root,base['manifest_sha256']);compat=Path(base['compat']);entry=Path(base['entry'])
 require(compat.is_relative_to(root)and entry.is_relative_to(root),'Actual own entry/config compatibility source')
 require(locks.get(str(compat))==base['compat_sha256']and str(entry)in locks,'Manifest-bound actual compatibility/entry')
 require(isinstance(base['worker'],str)and '.'in base['worker'],'Exact actual worker ID')
 require(base['manifest_env'].startswith('TASK4_')and base['manifest_env'].endswith('_SHA256'),'Explicit actual package manifest env')
 require(isinstance(base['source_pins'],dict)and bool(base['source_pins']),'Exact transitive base source/receipt pins required')
 for name,want in base['source_pins'].items():
  p=Path(name);require(p.is_absolute()and p.is_file()and not p.is_symlink()and sha(p)==want,'Actual transitive source/receipt drift '+name);locks[name]=want
 return locks
def verify(own=None):return package(HERE,own or os.environ['TASK4_NATIVE_CACHE_SHA256'])|verify_external()
