"""Real transformed admission/dispatch factories, with CPU collective fakes."""
import ast,hashlib,importlib.util,json,os,sys,types
from pathlib import Path
P=Path(__file__).resolve().parent;N=P.parent
s=(P/'packet4567/dispatch.py').read_text();tree=ast.parse(s)
def extract(names):
 nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.Assign))and (getattr(n,'name',None)in names)]
 ns={};exec(compile(ast.Module(body=nodes,type_ignores=[]),'actual-dispatch-cpu','exec'),ns);return ns
ns=extract({'require','_want','make_prepare','make_prepare_async','_rows','_result'})
ns.update(MIN_ROWS=1,MAX_ROWS=34304,PACKET_ROWS=frozenset((128,192,256,384,512)),_OWNERS={},_GATES={},_COUNTERS=__import__('collections').Counter(),_SELECTIONS={})
class Map:
 def data_ptr(self):return 19
 def numel(self):return 256
m=Map();want=ns['_want']
try:want(m,128);raise AssertionError('Missing owner admitted')
except RuntimeError:pass
provider=lambda:None
class Parent:_plan=provider
class Expert(Parent):
 _task3_global_e=256;_task3_local_e=64;_quant_mode='w4a8_mx'
 def _plan(self):pass
ns['_PROVIDER']=Parent._plan;ns['_EXPERT_CLASS']=Expert;ns['_EXPERT_PLAN']=Expert._plan
ns['_OWNERS'][19]=dict(map=m,ready=True,owners=[Expert()])
for n in range(1,34305):
 assert want(m,n)and want(m,n)
 ns['_GATES'].setdefault(19,{})[n]='polluted-history-ignored'
 assert want(m,n)
for n in (0,None,-1,34305):assert not want(m,n)
old=Expert._plan;Expert._plan=lambda self:None
try:want(m,128);raise AssertionError('Provider drift admitted')
except RuntimeError:pass
Expert._plan=old
# Real prepare closure: zero local input still selects by global counts.
class Tensor:
 shape=(0,4096);device='cpu';ndim=2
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
a=Tensor();ids=Tensor();ids.shape=(0,6);weights=Tensor();weights.shape=(0,6)
for counts,path in [([0,0,0,128],'packet'),([0,7,31,128],'fp8'),([0,0,0,257],'fp8'),([0,0,0,34305],'native_bf16')]:
 first=prepare(owner,a,weights,ids,256,m,False,None,True);second=prepare(owner,a,weights,ids,256,m,False,None,True);assert first==second
 assert list(ns['_SELECTIONS'].values())[-1]['path']==path
# Graph capturing async delegates same stable sync plan; no planning in prepare.
overlay._B=types.SimpleNamespace(torch=types.SimpleNamespace(cuda=types.SimpleNamespace(is_current_stream_capturing=lambda:True)))
async_prepare=ns['make_prepare_async'](lambda *x:'native_async',prepare,overlay,producer,lambda a:('q','scale'),layout,lambda:ctx)
counts=[0,7,31,128];send,recv=async_prepare(owner,a,weights,ids,256,m,False,None,True);assert send is None and recv()==prepare(owner,a,weights,ids,256,m,False,None,True)
for n in tree.body:
 if isinstance(n,ast.FunctionDef)and n.name in ('make_prepare','make_prepare_async'):
  assert not any(isinstance(x,ast.Attribute)and x.attr=='_plan'for x in ast.walk(n))
# Scope is the actual owner+global rows+defer mode; unrelated calls cannot corrupt admission.
assert 'process_weights_after_loading'in s and 'Every cold/cached' in s and 'ep._STATE["provider"] is Parent' in s
receipt_source=(P/'packet4567/operator_receipt.py').read_text();assert "m['relative_l2']<=.03"in receipt_source and "m['cosine']>=.999"in receipt_source
for p in P.rglob('*.py'):ast.parse(p.read_text(),filename=str(p))
os.environ['TASK4_PACKET4567_SHA256']=hashlib.sha256((P/'manifest.json').read_bytes()).hexdigest();sys.path.insert(0,str(P));import verify
locks=verify.verify()
# Build exact parent's config without importing CUDA or vLLM.
import build
parent=N/'nosplit/configs/agentx-2000-nosplit4567-20261202-01.json'
c=build.build(parent,'agentx-2000-packetnosplit4567-prepared01',Path('/home/zoujiarui/aiinfra/task4/results/packetnosplit4567-operator-UNRUN/summary.json'))
p=json.loads(parent.read_text());a=c['argv'];b=p['argv']
for option in ('--max-model-len','--max-num-seqs','--max-num-batched-tokens','--speculative-config','--compilation-config','--scheduler-cls','--prefill-schedule-interval'):
 assert a[a.index(option)+1]==b[b.index(option)+1],option
assert c['packet4567']['ragged']is False and c['packet4567']['PV']is False and c['packet4567']['no_split']is True and c['environment']['TASK4_NO_SPLIT']=='1'
# Exact original hook's nested wrapper preserves args but forces allow_ubatching false.
import inspect
hook_path=N/'nosplit/no_split.py';hook=ast.parse(hook_path.read_text())
node=next(n for n in ast.walk(hook)if isinstance(n,ast.FunctionDef)and n.name=='disabled');node.decorator_list=[]
def original(a,allow_ubatching=True,*,z=4):return a,allow_ubatching,z
ns_hook=dict(sig=inspect.signature(original),original=original)
exec(compile(ast.Module(body=[node],type_ignores=[]),'exact-no-split-wrapper','exec'),ns_hook)
assert ns_hook['disabled'](7,True,z=8)==(7,False,8)and ns_hook['disabled'](7,allow_ubatching=True)==(7,False,4)
assert 'import no_split'not in (P/'entry.py').read_text()and 'no_split.install()'in(P/'entry.py').read_text()
assert not any(k=='torch'or k.startswith('vllm')for k in sys.modules)
print(json.dumps(dict(passed=True,GPU_used=False,network=False,source_files=len(locks),admitted_row_range=[1,34304],tests=['all34304-first-repeat-after-polluted-history','fixed-packet-and-fp8-first-repeat','missing-owner-fail-closed','zero-local-global-rows','graph-sync-delegation','no-plan-in-prepare','immutable-ancestors-and-device-transforms','syntax','exact-parent-core-knobs','no-torch-vllm-import'])))
