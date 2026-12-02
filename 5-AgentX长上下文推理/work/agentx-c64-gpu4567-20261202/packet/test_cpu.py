"""Real transformed admission/dispatch factories, with CPU collective fakes."""
import ast,hashlib,importlib.util,json,os,sys,types
from pathlib import Path
P=Path(__file__).resolve().parent;N=P.parent
s=(P/'packet4567/dispatch.py').read_text();tree=ast.parse(s)
def extract(names):
 nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.Assign))and (getattr(n,'name',None)in names)]
 ns={};exec(compile(ast.Module(body=nodes,type_ignores=[]),'actual-dispatch-cpu','exec'),ns);return ns
ns=extract({'require','_want','make_prepare','make_prepare_async','_rows','_result'})
ns.update(ADMITTED_ROWS=frozenset((128,166,192,256,384,512)),PACKET_ROWS=frozenset((128,192,256,384,512)),_OWNERS={},_GATES={},_COUNTERS=__import__('collections').Counter(),_SELECTIONS={})
class Map:
 def data_ptr(self):return 19
 def numel(self):return 256
m=Map();want=ns['_want']
assert not want(m,257);ns['_GATES'][19]={257:'deterministic_grouped128'};assert not want(m,257)
try:want(m,128);raise AssertionError('Missing owner admitted')
except RuntimeError:pass
ns['_OWNERS'][19]=dict(map=m,ready=ns['ADMITTED_ROWS'])
for n in ns['ADMITTED_ROWS']:ns['_GATES'][19][n]='deterministic_grouped128'
for n in ns['ADMITTED_ROWS']:assert want(m,n)and want(m,n)
for n in (0,None,7,257,8192,34304):assert not want(m,n)
# Real prepare closure: zero local input still selects by global counts.
class Tensor:
 shape=(0,4096);device='cpu'
 def element_size(self):return 4
class Meta:
 def get_chunk_sizes_across_dp_rank(self):return counts
ctx=types.SimpleNamespace(dp_metadata=Meta())
class Region:
 def __enter__(self):pass
 def __exit__(self,*a):pass
owner=types.SimpleNamespace(_lora_context=None,is_sequence_parallel=False,_comm_region=lambda:Region())
class Group:
 def dispatch(self,q,w,i,**kw):return q,w,i,kw['extra_tensors']
overlay=types.SimpleNamespace(_ensure_agrs=lambda owner:Group())
producer=types.SimpleNamespace(quantize_packet=lambda *x:'packet')
ns['_packet_fields']=lambda *x:('q','scale','weights','ids')
layout=types.SimpleNamespace(make=lambda *x:None)
prepare=ns['make_prepare'](lambda *x:'native',overlay,producer,lambda a:('q','scale'),layout,lambda:ctx)
a=Tensor();ids=Tensor()
for counts,path in [([0,0,0,128],'packet'),([0,7,31,128],'fp8'),([0,0,0,257],'native_bf16')]:
 first=prepare(owner,a,0,ids,256,m,False,None,True);second=prepare(owner,a,0,ids,256,m,False,None,True);assert first==second
 assert list(ns['_SELECTIONS'].values())[-1]['path']==path
# Graph capturing async delegates same stable sync plan; no planning in prepare.
overlay._B=types.SimpleNamespace(torch=types.SimpleNamespace(cuda=types.SimpleNamespace(is_current_stream_capturing=lambda:True)))
async_prepare=ns['make_prepare_async'](lambda *x:'native_async',prepare,overlay,producer,lambda a:('q','scale'),layout,lambda:ctx)
counts=[0,7,31,128];send,recv=async_prepare(owner,a,0,ids,256,m,False,None,True);assert send is None and recv()==prepare(owner,a,0,ids,256,m,False,None,True)
for n in tree.body:
 if isinstance(n,ast.FunctionDef)and n.name in ('make_prepare','make_prepare_async'):
  assert not any(isinstance(x,ast.Attribute)and x.attr=='_plan'for x in ast.walk(n))
# Scope is the actual owner+global rows+defer mode; unrelated calls cannot corrupt admission.
assert 'process_weights_after_loading'in s and 'counts = sorted(ADMITTED_ROWS)'in s
assert 'relative_l2"] <= .03'in s and 'cosine"] >= .999'in s
for p in P.rglob('*.py'):ast.parse(p.read_text(),filename=str(p))
os.environ['TASK4_PACKET4567_SHA256']=hashlib.sha256((P/'manifest.json').read_bytes()).hexdigest();sys.path.insert(0,str(P));import verify
locks=verify.verify()
# Build exact parent's config without importing CUDA or vLLM.
import build
parent=N/'configs/agentx-c64-native4567-20261202-01.json'
c=build.build(parent,'agentx-2000-packet4567-prepared01',Path('/home/zoujiarui/aiinfra/task4/results/packet4567-operator-UNRUN/summary.json'))
p=json.loads(parent.read_text());a=c['argv'];b=p['argv']
for option in ('--max-model-len','--max-num-seqs','--max-num-batched-tokens','--speculative-config','--compilation-config','--scheduler-cls','--prefill-schedule-interval'):
 assert a[a.index(option)+1]==b[b.index(option)+1],option
assert c['packet4567']['ragged']is False and c['packet4567']['PV']is False
assert not any(k=='torch'or k.startswith('vllm')for k in sys.modules)
print(json.dumps(dict(passed=True,GPU_used=False,network=False,source_files=len(locks),admitted_rows=sorted(ns['ADMITTED_ROWS']),tests=['unknown257-first-repeat-after-plan','fixed-packet-and-fp8-first-repeat','missing-owner-fail-closed','zero-local-global-rows','graph-sync-delegation','no-plan-in-prepare','immutable-ancestors-and-device-transforms','syntax','exact-parent-core-knobs','no-torch-vllm-import'])))
