"""Fresh-process seq16 capacity guards; algorithms and token budgets unchanged."""
from pathlib import Path
import ast,hashlib,json,sys,functools,os
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
INSTALLED=False
PINS=json.loads((HERE/"pins.json").read_text())
def transformed(relative,replacements,name):
 path=ROOT/relative;raw=path.read_bytes()
 if hashlib.sha256(raw).hexdigest()!=PINS[relative]:raise RuntimeError("Source drift:"+relative)
 s=raw.decode()
 # Match source as imported through isolated path rewriter.
 s=s.replace("/home/zoujiarui/aiinfra/"+"task4",str(ROOT))
 for old,new,count in replacements:
  if s.count(old)!=count:raise RuntimeError("Capacity source anchor drift:"+old)
  s=s.replace(old,new,count)
 return compile(s,str(HERE/(name+".py")),"exec",dont_inherit=True)
def install():
 global INSTALLED
 if INSTALLED:return
 if os.environ.get("SYN_SEQ_CAPACITY")!="16":raise RuntimeError("Explicit16required")
 from balanced_k4_20261115 import overlay
 assert overlay._STATE is None and not overlay._MANAGERS
 old=overlay.eligible
 for relative,digest in PINS.items():
  if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=digest:raise RuntimeError("Pinned baseline drift:"+relative)
 node=ast.parse((ROOT/"runtime/patches/balanced_k4_20261115/overlay.py").read_text())
 node=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=="eligible")
 src=ast.unparse(node)
 assert src.count("(sch.max_num_seqs, sch.max_num_batched_tokens) == (32, 8576)")==1
 src=src.replace("(sch.max_num_seqs, sch.max_num_batched_tokens) == (32, 8576)","(sch.max_num_seqs, sch.max_num_batched_tokens) == (16, 8576)")
 scope={};exec(compile(src,str(HERE/"eligible16.py"),"exec"),overlay.__dict__,scope);fn=scope["eligible"]
 overlay.eligible=fn
 # Recompile two narrowly pinned implementation modules before any scheduler
 # or worker constructs state. Only exact seq-limit guards change.
 from balanced_k4_20261115 import mixed_overlay
 code=transformed("runtime/patches/balanced_k4_20261115/mixed_overlay.py",[("!= (4, 1, 1, 32, 8576)","!= (4, 1, 1, 16, 8576)",1)],"mixed16")
 exec(code,mixed_overlay.__dict__)
 from balanced_k4_20261115 import base_scheduler
 code=transformed("runtime/patches/balanced_k4_20261115/base_scheduler.py",[("self.max_num_active_reqs != 32","self.max_num_active_reqs != 16",1)],"base16")
 exec(code,base_scheduler.__dict__)
 INSTALLED=True
