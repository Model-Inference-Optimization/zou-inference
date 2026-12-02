"""Pinned pure-AST scheduler transformation and bounded CPU diagnostics."""
from __future__ import annotations
import ast,copy,hashlib,json,os
from collections import Counter
from pathlib import Path
SITE=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages')
PINS={
 'vllm/v1/core/sched/scheduler.py':'7dada16d9fe3e72a00da95dd4949c3b705d47b58056077fa0defd582ea593a45',
 'vllm/v1/core/sched/async_scheduler.py':'62b9d1d67e3df8c4c5194ddf237dd5d02a03af8b60c12d4ec5bee5d865212726',
 'vllm/v1/request.py':'8f98093de8e61138a444ab3dfdb1a1cc77bced2d11363cf144a054fdae89c204'}

def verify_sources():
 for rel,want in PINS.items():
  got=hashlib.sha256((SITE/rel).read_bytes()).hexdigest()
  if got!=want:raise RuntimeError('Scheduler source drift: '+rel+' '+got)
 return dict(PINS)

def transform_native(text):
 tree=ast.parse(text);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Scheduler')
 node=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='schedule'))
 loops=[n for n in ast.walk(node) if isinstance(n,ast.While) and ast.unparse(n.test)=='req_index < len(self.running) and token_budget > 0']
 if len(loops)!=1:raise RuntimeError('Unique native running loop required')
 loop=loops[0];idx=node.body.index(loop)
 node.body.insert(idx,ast.parse('_pp_decode_ids = set()').body[0])
 anchors=[i for i,n in enumerate(loop.body) if isinstance(n,ast.If) and ast.unparse(n.test)=='num_new_tokens == 0']
 if len(anchors)!=1:raise RuntimeError('Unique post-legality skip required')
 injected=ast.parse("""
_pp_candidate_decode = self._pp_is_complete_decode(request, num_new_tokens)
if _pp_candidate_decode and len(_pp_decode_ids.intersection(num_scheduled_tokens)) >= self._pp_decode_cap:
    req_index += 1
    continue
""").body
 loop.body[anchors[0]+1:anchors[0]+1]=injected
 commits=[i for i,n in enumerate(loop.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='num_scheduled_tokens[request_id]']
 if len(commits)!=1:raise RuntimeError('Unique native schedule commit required')
 loop.body.insert(commits[0]+1,ast.parse("""
if _pp_candidate_decode:
    _pp_decode_ids.add(request_id)
""").body[0])
 node=ast.fix_missing_locations(node)
 # Remove only the three inserted sites, proving all native code survives.
 undo=copy.deepcopy(node);ul=next(n for n in ast.walk(undo) if isinstance(n,ast.While) and ast.unparse(n.test)=='req_index < len(self.running) and token_budget > 0')
 undo.body.remove(undo.body[undo.body.index(ul)-1])
 ua=next(i for i,n in enumerate(ul.body) if isinstance(n,ast.If) and ast.unparse(n.test)=='num_new_tokens == 0');del ul.body[ua+1:ua+3]
 uc=next(i for i,n in enumerate(ul.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='num_scheduled_tokens[request_id]');del ul.body[uc+1]
 original=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='schedule')
 if ast.dump(undo,include_attributes=False)!=ast.dump(original,include_attributes=False):raise RuntimeError('AST outside cap changed')
 return node

def compile_schedule(native):
 verify_sources();node=transform_native((SITE/'vllm/v1/core/sched/scheduler.py').read_text())
 ns=dict(native.__globals__);ns['__name__']=__name__;result={}
 m=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
 exec(compile(ast.fix_missing_locations(m),str(Path(__file__).with_name('native_schedule.py')),'exec'),ns,result)
 return result['schedule']

def is_complete_decode(req,n):
 # Native state may contain speculative placeholders; actual prompt frontier is
 # authoritative. Prefix replay/prefill is never counted as decode.
 expected=req.num_tokens_with_spec+req.num_output_placeholders-req.num_computed_tokens
 return (not req.is_prefill_chunk and req.num_computed_tokens>=req.num_prompt_tokens
         and 1<=n<=5 and n==expected)


class Summary:
 def __init__(self,cap,path):
  self.cap=cap;self.path=Path(path);self.hist=Counter();self.steps=0;self.nonempty=0;self.first=[]
 def record(self,owner,before,out):
  prefill=sum(1 for rid in out.num_scheduled_tokens if before.get(rid,True))
  decode=len(out.num_scheduled_tokens)-prefill
  key=(prefill,decode)
  # Saturated bucket bounds the histogram regardless of untrusted input counts.
  self.hist[(min(prefill,64),min(decode,64))]+=1;self.steps+=1;self.nonempty+=bool(out.total_num_scheduled_tokens)
  if len(self.first)<256:self.first.append([self.steps,prefill,decode])
  if self.steps<=16 or self.steps%128==0:self.flush()
 def flush(self):
  record={'schema':1,'pid':os.getpid(),'cap':self.cap,'steps':self.steps,'nonempty_steps':self.nonempty,'empty_steps':self.steps-self.nonempty,'histogram':[{'prefill_requests':p,'decode_requests':d,'steps':n} for (p,d),n in sorted(self.hist.items())],'first256_steps':self.first,'model_outputs_recorded':False,'request_ids_recorded':False,'timings_recorded':False}
  self.path.parent.mkdir(parents=True,exist_ok=True)
  tmp=self.path.with_name(self.path.name+'.tmp-'+str(os.getpid()));tmp.write_text(json.dumps(record,indent=2));tmp.replace(self.path)
