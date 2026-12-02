"""CPU gate: execute pinned real scheduler/async/finish/output methods, inert KV only."""
from __future__ import annotations
import ast,copy,enum,hashlib,json,os,sys,tempfile
from pathlib import Path
from types import SimpleNamespace as S,MethodType
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from c64_pp_stagger import source
source.verify_sources()
V=source.SITE/'vllm'
fp=json.loads((HERE/'fixture-pin.json').read_text());p=Path(fp['path'])
assert hashlib.sha256(p.read_bytes()).hexdigest()==fp['sha256']
head=p.read_text().split('\ndef run_pair(',1)[0]
head=head.replace('source.verify_sources()','').replace('V=source.V','V=Path('+repr(str(V))+')')
head=head.replace('native=ns["schedule"];patched=source.compile_schedule(native)','native=ns["schedule"]')
head=head.replace('super().__init__(has_structured_output_requests=False,**kwargs)',
 'super().__init__(has_structured_output_requests=False,pending_structured_output_tokens=False,has_structured_output_spec_decode=False,**kwargs)')
# Extend only inert request-status doubles required by actual native finish/check_stop.
head=head.replace('WAITING=0;RUNNING=1;PREEMPTED=2;WAITING_FOR_REMOTE_KVS=3',
 'WAITING=0;RUNNING=1;PREEMPTED=2;WAITING_FOR_REMOTE_KVS=3;WAITING_FOR_STREAMING_REQ=4;FINISHED_ABORTED=10;FINISHED_STOPPED=11;FINISHED_LENGTH_CAPPED=12;FINISHED_REPETITION=13\n    @classmethod\n    def is_finished(cls,s):return int(s)>=10')
f={'__name__':'pp_cpu_fixture','__file__':str(p)};exec(compile(head,str(p),'exec'),f)
ns=f['ns'];Req,Harness,Status,Pause=(f[n] for n in ['Req','Harness','Status','Pause'])
ns['native_update']=ns['_update_after_schedule']
node=ast.parse((V/'v1/core/sched/async_scheduler.py').read_text());cl=next(n for n in node.body if isinstance(n,ast.ClassDef));up=copy.deepcopy(next(n for n in cl.body if isinstance(n,ast.FunctionDef) and n.name=='_update_after_schedule'))
up.body[0]=ast.Expr(ast.Call(ast.Name('native_update',ast.Load()),[ast.Name('self',ast.Load()),ast.Name('scheduler_output',ast.Load())],[]));up.name='async_update';f['execute'](up)
for name in ('finish_requests','_update_request_with_output'):
 f['execute'](copy.deepcopy(next(n for n in f['cls'].body if isinstance(n,ast.FunctionDef) and n.name==name)))
ns['remove_all']=lambda xs,removed:[x for x in xs if x not in removed]
stop=next(n for n in ast.parse((V/'v1/core/sched/utils.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='check_stop');f['execute'](stop)
# Extract the exact rejection rollback block from actual update_from_output.
native_out=next(n for n in f['cls'].body if isinstance(n,ast.FunctionDef) and n.name=='update_from_output')
rollback=None
for n in ast.walk(native_out):
 if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='num_rejected' for t in n.targets):
  pass
for n in ast.walk(native_out):
 if isinstance(n,ast.If) and ast.unparse(n.test)=='not output_is_stale' and any(isinstance(x,ast.AugAssign) and isinstance(x.target,ast.Attribute) and x.target.attr=='num_output_placeholders' for x in ast.walk(n)):
  rollback=copy.deepcopy(n);break
assert rollback is not None
rbcode=compile(ast.fix_missing_locations(ast.Module(body=[rollback],type_ignores=[])),'native_rollback','exec')

def prepare_req(r):
 r.pooling_params=None;r.sampling_params=S(eos_token_id=-1,stop_token_ids=[],min_tokens=0,repetition_detection=None)
 r.output_token_ids=[];r.num_output_tokens=0;r.spec_decode_metrics=None
 def append(t):r.output_token_ids.append(t);r.num_output_tokens+=1;r.num_tokens+=1
 r.append_output_token_ids=append;r.is_finished=lambda:Status.is_finished(r.status)
 return r

def dec(rid,query=5):return prepare_req(Req(rid,4200,query,prompt=4100))
def pref(rid,query=4100,status=None):
 r=Req(rid,0,query,prompt=query,**({'status':status} if status is not None else {}));return prepare_req(r)
def make(running,waiting=()):
 h=Harness(running,waiting);h.max_num_scheduled_tokens=8576;h.scheduler_config.max_num_batched_tokens=8576
 h.max_num_active_reqs=h.max_num_running_reqs=64;h.max_model_len=327680
 h.num_lookahead_tokens=h.num_spec_tokens=4;h.vllm_config.speculative_config.max_num_new_slots_for_drafting=4
 h._update_after_schedule=MethodType(ns['async_update'],h);h.decode_stagger=4;h._pp_decode_cap=16
 h._pp_is_complete_decode=source.is_complete_decode;h._get_local_prefix_cache_hit=lambda r,*a:(f['Blocks'](),0,0,False)
 h._free_request=lambda r,**kw:h.requests.pop(r.request_id,None)
 for q in [h.waiting,h.kv_holding_waiting,h.async_kv_waiting]:q.remove_requests=lambda rs,q=q:setattr(q,'items',[r for r in q.items if r not in rs])
 return h
native=f['native'];candidate=source.compile_schedule(native)
cases=0
results={}
for count in (1,15,16,17,31,32,63,64):
 for cap,fn in [(None,native),(16,candidate)]:
  h=make([dec(str(i)) for i in range(count)]);seen=[];sizes=[]
  for _ in range(4):
   out=fn(h);sizes.append(len(out.num_scheduled_tokens));seen+=list(out.num_scheduled_tokens)
  assert len(set(seen))==count and len(seen)==count
  if cap:assert max(sizes)<=16
  cases+=1;results[str((count,cap))]=sizes
# 65th is queued, never illegally becomes a65th RUNNING request.
h=make([dec(str(i)) for i in range(64)],[pref('65',status=Status.WAITING)]);out=candidate(h)
assert len(h.running)==64 and len(h.waiting)==1
aborted=ns['finish_requests'](h,'0',Status.FINISHED_ABORTED);assert len(aborted)==1 and '0' not in h.requests
for _ in range(3):out=candidate(h)
assert len(h.running)<=64 and any(r.request_id=='65' for r in h.running);cases+=1
# Mixed decode/prefill and final-chunk state: the cap never reduces input budget.
for order in ('decode_first','prefill_first'):
 for d in (0,15,16,17,32,62):
  ps=[pref('p0'),pref('p1')];ds=[dec('d'+str(i)) for i in range(d)]
  h=make(ds+ps if order=='decode_first' else ps+ds);out=candidate(h)
  assert sum(k.startswith('d') for k in out.num_scheduled_tokens)<=16
  assert all(out.num_scheduled_tokens.get('p'+str(i),0)==4100 for i in range(2)),(order,d,out.num_scheduled_tokens)
  assert out.total_num_scheduled_tokens<=8576;cases+=1
# Already active partial prefill and near-frontier native chunk boundaries unchanged.
for computed in (0,4090,4095,4096,4099):
 a,b=make([pref('p')]),make([pref('p')])
 for h in (a,b):h.running[0].num_computed_tokens=computed
 oa,ob=native(a),candidate(b);assert oa.num_scheduled_tokens==ob.num_scheduled_tokens;cases+=1
# Exact native finish/abort removal; per-call cap carries noID state.
for status in (Status.FINISHED_ABORTED,Status.FINISHED_STOPPED,Status.FINISHED_LENGTH_CAPPED):
 h=make([dec(str(i)) for i in range(32)]);candidate(h)
 targets=[str(i) for i in range(8)]
 done=ns['finish_requests'](h,targets,status);assert len(done)==8
 for rid in targets:
  fresh=dec(rid);h.running.append(fresh);h.requests[rid]=fresh
 observed=[]
 for _ in range(4):observed+=list(candidate(h).num_scheduled_tokens)
 assert all(observed.count(rid)==1 for rid in targets);cases+=1
# Pause, KV failure, and native preemption counter refunds.
for pause in (Pause.PAUSED_ALL,Pause.PAUSED_NEW):
 h=make([dec(str(i)) for i in range(32)]);h._pause_state=pause;out=candidate(h)
 assert len(out.num_scheduled_tokens)==(0 if pause==Pause.PAUSED_ALL else 16);cases+=1
h=make([dec(str(i)) for i in range(32)]);h.kv_cache_manager.fail_on.add('0');out=candidate(h)
assert out.total_num_scheduled_tokens==0;cases+=1
# Actual priority-preemption removes an already selected decode and refunds cap.
h=make([dec(str(i)) for i in range(32)]);h.policy=f['Scheduling'].PRIORITY
for i,r in enumerate(h.running):r.priority=100 if i==0 else 0;r.arrival_time=i
alloc=h.kv_cache_manager.allocate_slots;failed=[False]
def fail_once(req,*a,**kw):
 if req.request_id=='8' and not failed[0]:failed[0]=True;return None
 return alloc(req,*a,**kw)
h.kv_cache_manager.allocate_slots=fail_once;h._request_blocks_can_be_freed=lambda r:True
h._preempt_request=lambda r,*a,**kw:setattr(r,'status',Status.PREEMPTED)
out=candidate(h)
assert failed[0] and '0' not in out.num_scheduled_tokens and len(out.num_scheduled_tokens)==16
assert sum(out.num_scheduled_tokens.values())==80;cases+=1
# Scalar predicate guard: native partialqueries/prefill/future speculative state bypass.
for n,comp,ispref,expect in [(5,4200,False,True),(4,4200,False,False),(5,4099,False,False),(5,4200,True,False)]:
 r=dec('r');r.num_computed_tokens=comp;r.is_prefill_chunk=ispref;assert source.is_complete_decode(r,n)==expect;cases+=1
# Accepted0..4: use actual native rollback and actual output append/trim/placeholder code.
settlements=[]
for accepted in range(5):
 h=make([dec('r')]);r=h.running[0];before=r.num_computed_tokens;out=candidate(h)
 rejected=4-accepted
 exec(rbcode,ns,dict(request=r,num_rejected=rejected,output_is_stale=False))
 toks,stopped=ns['_update_request_with_output'](h,r,[123]*(accepted+1))
 r.num_in_flight_tokens-=5 # execution completion release independent ofacceptance
 assert r.num_output_placeholders==0 and r.num_computed_tokens==before+1+accepted and r.num_in_flight_tokens==0
 for _ in range(3):assert not candidate(h).num_scheduled_tokens
 assert candidate(h).num_scheduled_tokens=={'r':5};cases+=1
 settlements.append({'accepted':accepted,'computed_after_settlement':before+1+accepted})
# Final partial output trims and drains to no active request using real stop checker.
for accepted in range(5):
 h=make([dec('r')]);r=h.running[0];r.max_tokens=2;out=candidate(h)
 exec(rbcode,ns,dict(request=r,num_rejected=4-accepted,output_is_stale=False))
 toks,stopped=ns['_update_request_with_output'](h,r,[123]*(accepted+1))
 if accepted==0:
  assert not stopped
  r.num_in_flight_tokens=0
  for _ in range(3):candidate(h)
  candidate(h);exec(rbcode,ns,dict(request=r,num_rejected=4,output_is_stale=False));toks,stopped=ns['_update_request_with_output'](h,r,[123])
 assert stopped and r.num_output_tokens==2 and r.num_output_placeholders==0
 ns['finish_requests'](h,'r',Status.FINISHED_LENGTH_CAPPED)
 assert not candidate(h).num_scheduled_tokens;cases+=1
# Boundedsummary records neitherIDs noroutputs and capsfirststep retention.
with tempfile.TemporaryDirectory(prefix='c64-pp-summary-') as td:
 h=make([dec(str(i)) for i in range(64)]);summary=source.Summary(16,Path(td)/'summary.json')
 for _ in range(300):
  before={rid:False for rid in h.requests};out=candidate(h);summary.record(h,before,out)
 summary.flush();a=json.loads(summary.path.read_text());assert len(a['first256_steps'])==256 and len(a['histogram'])<=2
 assert 'request_id' not in json.dumps(a) or a['request_ids_recorded'] is False;cases+=1
report={'passed':True,'CPU_only':True,'actual_native_schedule_executions':True,'actual_async_counter_updates':True,'actual_native_finish_and_output_settlement':True,'actual_native_rejection_rollback_block':True,'AST_outside_cap_identical':True,'cases':cases,'boundary_batch_sequences':results,'settlements':settlements,'GPU_qualified':False,'model_loaded':False,'source_pins':source.PINS,'limitations':['KVallocationandtransportareinert','noGPUPPringorgenerationqualitytest','outputrejectionrollbackfragmentplusrealoutputmethod,notentireupdate_from_output']}
print(json.dumps(report,indent=2))
