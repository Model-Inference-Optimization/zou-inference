"""Explicit source-locked physical GPU guard migration; no arithmetic changes."""
import ast,hashlib,importlib.abc,importlib.machinery,importlib.util,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
ROWS=json.loads((ROOT/'device-sources.json').read_text())
def source(row):
 raw=Path(row['path']).read_bytes()
 if hashlib.sha256(raw).hexdigest()!=row['original_sha256']:raise RuntimeError('Original source drift '+row['path'])
 text=raw.decode()
 if text.count("'0,1,2,3'")!=row['changes']:raise RuntimeError('Device guard anchor count')
 text=text.replace("'0,1,2,3'","'4,5,6,7'")
 if row.get("worker_identity_change"):
  if text.count("raggedoff.worker.PrefillNoRaggedWorker")!=1:raise RuntimeError("Worker identity anchor")
  text=text.replace("raggedoff.worker.PrefillNoRaggedWorker","pv4567.worker.NativePVNoSplitWorker")
 if hashlib.sha256(text.encode()).hexdigest()!=row['executed_sha256']:raise RuntimeError('Executed device source drift')
 return text
class Loader(importlib.machinery.SourceFileLoader):
 def __init__(self,name,row):super().__init__(name,row['path']);self.row=row
 def get_code(self,fullname):return compile(source(self.row),self.path,'exec',dont_inherit=True)
class Finder(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  row=ROWS.get(fullname)
  if row is None:return None
  return importlib.util.spec_from_file_location(fullname,row['path'],loader=Loader(fullname,row))
def install():
 if os.environ.get('CUDA_VISIBLE_DEVICES')!='4,5,6,7':raise RuntimeError('Physical4567 only')
 for row in ROWS.values():ast.parse(source(row))
 sys.meta_path.insert(0,Finder())
def load_compat(path):
 row=ROWS['raggedoff.config_compat']
 if str(path)!=row['path']:raise RuntimeError('Exact actual compatibility source')
 name='_task4_actual_cache_base_config_compat';spec=importlib.util.spec_from_file_location(name,path,loader=Loader(name,row));m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
