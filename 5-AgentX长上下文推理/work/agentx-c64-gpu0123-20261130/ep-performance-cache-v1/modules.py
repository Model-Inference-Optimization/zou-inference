"""Allowlist only exact old cache/router/scheduler files; never old sitecustomize."""
import importlib.abc,importlib.machinery,importlib.util,sys
from pathlib import Path
from contracts import external,require,sha
_INSTALLED=False
class Finder(importlib.abc.MetaPathFinder):
 def __init__(self,sources):self.sources=sources
 def find_spec(self,fullname,path=None,target=None):
  if fullname in('task4_short_prefill','task4_short_prefill_accounting'):
   row=self.sources[fullname+'.scheduler'];p=Path(row['path']).parent
   spec=importlib.machinery.ModuleSpec(fullname,None,is_package=True);spec.submodule_search_locations=[str(p)];return spec
  row=self.sources.get(fullname)
  if row is None:return None
  p=Path(row['path']);require(sha(p)==row['sha256'],'Exact reused source '+fullname)
  return importlib.util.spec_from_file_location(fullname,p,submodule_search_locations=[str(p.parent)]if row['package']else None)
def install():
 global _INSTALLED
 if _INSTALLED:return
 sources=external()['modules']
 require(not any(n in sys.modules for n in sources),'Original service components must not be loaded before explicit child entry')
 sys.meta_path.insert(0,Finder(sources));_INSTALLED=True
