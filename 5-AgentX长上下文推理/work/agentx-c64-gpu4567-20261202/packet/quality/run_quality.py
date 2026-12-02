#!/usr/bin/env python3
"""CPU-prepared fresh GPU4-7 quality gate. Only --run sends requests."""
import argparse,ast,hashlib,importlib.util,json,struct,sys,time,traceback,types
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.request import Request,urlopen
import identity4567 as identity

T=Path('/home/zoujiarui/aiinfra/task4');W=T/'work/agentx-c64-gpu0123-20261130';NEW=T/'work/agentx-c64-gpu4567-20261202/packet'
ORACLE=T/'results/agentx-2000-epdet-stable-decode-20261130T1400'
STABLE=T/'results/agentx-2000-epdet-no-ragged-cache-20261130T1715'
FIXTURE=W/'configs/k6-quality-prompts-20261130T1014.json';BASE='http://127.0.0.1:18131'
PINS={W/'ep-native-dbo-v5/target-parent-source.txt':'066cef6c7f479700bbfecf406b759e0335b2064a7910bc6f0e24a352a4d8b55d',W/'ep-native-dbo-v5/target_compare.py':'ad59c4e19a122ec40e4aeee74871834c9c02952aa8de72ed5e7423e98297284f',W/'ep-native-dbo-v5/run_gate.py':'acf1547e48f37a3d47d075dc7ba96c613b967092bd1a831c0a06dc6a50ee9baf',W/'cache-candidates/replay_shared_fs.py':'85e2f02b9cd4af3b146a75148added7da05d66180fb057d7b1882f973b2d0867'}

def require(ok,msg):
 if not ok:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
 with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def token_hash(x):return hashlib.sha256(b''.join(struct.pack('<I',t)for t in x)).hexdigest()
def pin_tree(p):return {str(x):sha(x)for x in sorted(p.rglob('*'))if x.is_file() and not x.is_symlink()}
def rpc(method,*args):
 body=dict(method=method,args=args,kwargs={},timeout=120)
 with urlopen(Request(BASE+'/collective_rpc',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'}),timeout=180) as r:return json.load(r)
def statuses(d,label):
 out=d/('dbo-status-'+label);require(not out.exists(),'Fresh rank-status evidence')
 write(d/('dbo-status-'+label+'-rpc.json'),rpc('task4_native_dbo_status',str(out)))
 rows=[]
 for rank in range(4):
  row=json.loads((out/('rank'+str(rank)+'.json')).read_text());s=row['selectors'];m=row['moe']
  require(row['rank']==rank and row['generation']==d.name and row['active'],'Rank and current generation')
  require(s['qualification_status_ok']and s['validation_started']and not s['failures']and all(v['error_code']==0 and v['guards']for v in s['modes'].values()),'Original selector sticky validation')
  require(m['active']and not m['failures']and row['fc1']['active']and not row['target_probe']['errors'],'Native MoE/FC1/target sticky status')
  require(row['ragged']['active']is False and 'native_pv'not in row,'Actual no-ragged and PV-off')
  for key in ('tiled_prefill','tiled_decode'):
   s=row[key];require(s['active']and s['qualification_status_ok']and s['guards']and s['error_code']==0 and not s['failures']and s['rank']==rank and s['generation']==d.name,'Actual allrank tiled sticky status')
  packet=row['packet4567']
  require(packet['active']and packet['admission_history_independent']and not packet['failures']and packet['owners_ready']and packet['owner_maps']>0,'Packet owner admission and sticky failures')
  require(packet['admitted_rows']==[128,166,192,256,384,512],'Exact immutable row admission')
  rows.append(row)
 require({p.name for p in out.glob('*.json')}=={'rank'+str(r)+'.json'for r in range(4)},'Exactly four rank status files')
 require(len({r["packet4567"]["admission_fingerprint"]for r in rows})==1,"All-rank exact admission fingerprint")
 return rows

def original_target():
 p=W/'ep-native-dbo-v5/target-parent-source.txt';raw=p.read_text()
 changes=[("extension!='epdiag.worker.DeterministicEPProbeWorker'","extension!='packet4567.worker.Packet4567Worker'"),('from epdiag.target_probe import token_hash','# original token_hash supplied by the audited controller namespace'),("    spec=importlib.util.spec_from_file_location('_target_teacherforce_lock',BENCH);bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)","    bench=types.SimpleNamespace(service_snapshot=identity.snapshot)")]
 for old,new in changes:
  require(raw.count(old)==1,'Exact original target adaptation anchor');raw=raw.replace(old,new,1)
 ns=dict(__name__='_current4567_original_target',__file__=str(p),types=types,identity=identity,token_hash=token_hash)
 exec(compile(raw,str(p)+'::current4567identity','exec'),ns);ns['BASE']=BASE
 return types.SimpleNamespace(**ns)

def original_output():
 p=W/'ep-native-dbo-v5/run_gate.py';raw=p.read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)and n.name=='output_round')
 fn='\n'.join(raw.splitlines()[node.lineno-1:node.end_lineno])+'\n';old='pool.submit(item)for item in selected';new='pool.submit(submit,item)for item in selected'
 require(fn.count(old)==1,'Exact original output one-callsite repair');fn=fn.replace(old,new,1)
 ns=dict(ThreadPoolExecutor=ThreadPoolExecutor,as_completed=as_completed,json=json,Request=Request,urlopen=urlopen,BASE=BASE,require=require)
 exec(compile(fn,str(p)+'::original_output_callsite_fix','exec'),ns);return ns['output_round']

def compare_outputs(candidate,reference):
 def rows(p):
  rr=[json.loads(x)for x in p.read_text().splitlines()if x];out={}
  require(len(rr)==4,'Exact four complete output records')
  for r in rr:
   k=(r['rank'],r['label']);u=r['result']['usage'];c=r['result']['choices']
   require(k not in out and r['ok']and u['completion_tokens']==128 and u['prompt_tokens_details']['cached_tokens']==0 and len(c)==1 and c[0]['finish_reason']=='length'and c[0]['token_ids']==r['token_ids']and len(r['token_ids'])==128,'Actual full output128/cache0 record')
   out[k]=r['token_ids']
  return out
 a,b=rows(candidate),rows(reference);require(a==b,'Full output token identities differ from stable1715 oracle')
 return dict(passed=True,rows=4,output_tokens_per_request=128,complete_token_ids_equal=True,reference=str(reference),reference_sha256=sha(reference))

def sharedfs(d,out):
 p=W/'cache-candidates/replay_shared_fs.py';ns=dict(__name__='_original_sharedfs_4567',__file__=str(p));exec(compile(p.read_text(),str(p)+'::current4567identity','exec'),ns)
 ns['BASE']=BASE;ns['identity_snapshot']=lambda directory,live:identity.snapshot(directory,live=live)
 before=identity.snapshot(d,live=True);native=ns['import_original']();args=types.SimpleNamespace(service_dir=d,output=out,context=65536,settle_s=8.,expect_cross_rank=True,service_run=d.name,service=BASE,token_ids=True,record_output_token_ids=True)
 replay=ns['replay_class'](native)(args,before);out.mkdir(exist_ok=False)
 write(out/'service-lock-before.json',before);write(out/'helper-manifest.json',dict(original_helper=str(p),original_helper_sha256=sha(p),controller_sha256=sha(__file__),identity_sha256=sha(Path(identity.__file__)),physical_gpus=[4,5,6,7],service=BASE,body_generation='unchanged native SharedFSReplay.run',historical_receipts_reused_as_current_qualification=False))
 native.ensure_idle(replay.snapshot('before_replay'));passed=replay.run(before['pid']);raw=(out/'summary.json').read_bytes();(out/'native-summary.json').write_bytes(raw)
 q=ns['qualify_summary'](json.loads(raw));q['ledger']=ns['qualify_ledger'](out/'requests.jsonl');q['native_return']=bool(passed);q['passed']=q['passed']and bool(passed)and q['ledger']['passed'];q['native_summary_sha256']=hashlib.sha256(raw).hexdigest();write(out/'qualification.json',q)
 after=identity.snapshot(d,live=True);write(out/'service-lock-after.json',after);require(before==after and q['passed'],'Original SharedFS16/cache/full32 output validation')
 return q

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');ap.add_argument('--service-dir',type=Path);ap.add_argument('--fixture',type=Path,default=FIXTURE);ap.add_argument('--label',default=time.strftime('q4567%Y%m%dT%H%M%S',time.gmtime()));a=ap.parse_args()
 if not a.run:print(json.dumps(dict(run=False,network=False,GPU_used=False,physical_gpus=[4,5,6,7],service=BASE,requests=dict(target=8,mixed_output=8,balanced_output=8,sharedfs=16),full_model_quality_qualified=False)));return
 require(a.service_dir is not None and a.label.isalnum()and len(a.label)<=30,'Explicit current generation and bounded fresh label')
 d=a.service_dir.resolve();fixture=a.fixture.resolve();require(d!=STABLE and d!=ORACLE,'Never qualify a historical run as current')
 for p,h in PINS.items():require(sha(p)==h,'Immutable original source drift '+str(p))
 before=identity.snapshot(d,live=True);require(Path(json.loads((d/'effective-config.json').read_text())['argv'][1]).is_relative_to(NEW),'Actual entry in new isolated worktree')
 out=d/('quality-'+a.label);out.mkdir(exist_ok=False);reference_pins=pin_tree(ORACLE);stable_pins={}
 for p in [STABLE/'balanced-no-ragged-complete.json',STABLE/'root-postbalanced-quality-01/complete.json',STABLE/'sharedfs-no-ragged-01/qualification.json']:
  require(json.loads(p.read_text())['passed'],'Previously qualified stable oracle');stable_pins[str(p)]=sha(p)
 for name in ('one','two','balancedone','balancedtwo'):
  p=STABLE/('output-native-dbo-'+name)/'requests.jsonl';stable_pins[str(p)]=sha(p)
 start=dict(current_identity=before,controller_sha256=sha(__file__),identity_sha256=sha(Path(identity.__file__)),original_sources={str(p):h for p,h in PINS.items()},fixture=str(fixture),fixture_sha256=sha(fixture),oracle=str(ORACLE),oracle_pins=reference_pins,stable1715_pins=stable_pins,thresholds_relaxed=False,historical_receipts_reused_as_current_qualification=False)
 write(out/'start.json',start);summary=dict(passed=False,complete=False,formal_eligible=False,full_model_quality_qualified=False,long_output1024_qualified=False,thresholds_relaxed=False,raw_retained=True)
 try:
  # Keep sticky failures: refuse any second begin/reset on the same live service.
  pre_dir=d/('dbo-status-'+a.label+'prevalidation');require(not pre_dir.exists(),'Fresh exported prevalidation status')
  pre=rpc('task4_native_dbo_status',str(pre_dir));write(out/'pre-validation-status.json',pre)
  pre_rows=[json.loads((pre_dir/('rank'+str(rank)+'.json')).read_text())for rank in range(4)]
  require(len(pre_rows)==4 and {r['rank']for r in pre_rows}==set(range(4)),'All four current pre-validation ranks')
  require(all(not r['selectors']['validation_started'] and not r['selectors']['failures'] and not r['moe']['failures'] and not r['target_probe']['errors']for r in pre_rows),'Fresh validation only; never reset an already validated run or failures')
  write(out/'validation-begin.json',rpc('task4_native_dbo_begin_validation'));initial=statuses(d,a.label+'initial')
  target=original_target();selected=target.select(fixture,'mixed');compare=load('_unchanged4567compare',W/'ep-native-dbo-v5/target_compare.py');target_dirs=[]
  for repeat in (1,2):
   stage=a.label+'t'+str(repeat);path=d/('target-probe-'+stage);target.run(d,fixture,path,stage,'mixed');target_dirs.append(path);statuses(d,a.label+'target'+str(repeat))
   result=compare.compare(ORACLE/('target-probe-decodequalmixed'+str(repeat)),path);write(out/('crossstable-'+str(repeat)+'.json'),result);require(result['passed']and result['rows']==4,'Original full-vocab L2/cos stable1400 gate')
   rr,_=compare.rows(ORACLE/('target-probe-decodequalmixed'+str(repeat)));cc,_=compare.rows(path);write(out/('crossstable-bytes-'+str(repeat)+'.json'),dict(all_full_vectors_byte_exact=all(rr[k][0]['sha256']==cc[k][0]['sha256']for k in rr),rows=4))
  repeat_result=compare.compare(*target_dirs);write(out/'target-repeat.json',repeat_result);require(repeat_result['passed'],'Repeated target logits')
  output=original_output();a1=a.label+'one';a2=a.label+'two';require(output(d,selected,a1)==output(d,selected,a2),'Actual full128 mixed repeat')
  for label,old in ((a1,'one'),(a2,'two')):write(out/('stable-output-'+old+'.json'),compare_outputs(d/('output-native-dbo-'+label)/'requests.jsonl',STABLE/('output-native-dbo-'+old)/'requests.jsonl'))
  statuses(d,a.label+'mixedoutput');balanced_initial=statuses(d,a.label+'balancedinitial')
  cases=json.loads(fixture.read_text())['cases'];long=[c for c in cases if c['id']=='code65536'];require(len(long)==1 and len(long[0]['prompt'])==65536 and token_hash(long[0]['prompt'])==long[0]['prompt_sha256'],'Original exact balanced prompt')
  selected_balanced=[dict(rank=r,label='balancedcode65536rank'+str(r),tokens=long[0]['prompt'])for r in range(4)];b1=a.label+'balancedone';b2=a.label+'balancedtwo'
  require(output(d,selected_balanced,b1)==output(d,selected_balanced,b2),'Actual balanced full128 repeat');balanced_final=statuses(d,a.label+'balancedfinal')
  for label,old in ((b1,'balancedone'),(b2,'balancedtwo')):write(out/('stable-output-'+old+'.json'),compare_outputs(d/('output-native-dbo-'+label)/'requests.jsonl',STABLE/('output-native-dbo-'+old)/'requests.jsonl'))
  counters=[]
  for rank in range(4):
   for lane in range(2):
    dm=balanced_final[rank]['moe']['calls'][lane]-balanced_initial[rank]['moe']['calls'][lane];de=balanced_final[rank]['moe']['expert_calls'][lane]-balanced_initial[rank]['moe']['expert_calls'][lane];require(dm>0 and de>0,'Actual all four rank / both lane DBO activation');counters.append(dict(rank=rank,lane=lane,moved_delta=dm,expert_delta=de))
   require(balanced_final[rank]['moe']['frontend']['capped_calls']>balanced_initial[rank]['moe']['frontend']['capped_calls'],'Actual allrank cap growth')
  write(out/'balanced-activation.json',dict(passed=True,actual_all4_bothlane_counters=counters,numeric_cross_reference_for_balanced_full_logits=False))
  shared=sharedfs(d,d/('sharedfs-'+a.label));final=statuses(d,a.label+'final');growth=[]
  for mode in ('tiled_prefill','tiled_decode'):
   ds=[final[r][mode]['calls']-initial[r][mode]['calls']for r in range(4)];require(all(x>=0 for x in ds)and sum(ds)>0,'Actual tiled callback activity');growth.append(dict(mode=mode,allrank_delta=ds))
  paths=[]
  for r in range(4):
   counters=final[r]['packet4567']['counters'];startc=initial[r]['packet4567']['counters']
   packet_delta=sum(counters.get(k,0)-startc.get(k,0)for k in ('sync_packet_calls_not_replays','async_packet_calls_not_replays'))
   fp8_delta=sum(counters.get(k,0)-startc.get(k,0)for k in ('sync_fp8_calls_not_replays','async_fp8_calls_not_replays'))
   require(packet_delta>0,'Actual source packet model activation on all ranks')
   require(fp8_delta>0,'Separate source-FP8 global166 model activation required on all ranks; absent coverage is failure')
   require(counters.get('fp8_expert_calls_not_replays',0)>startc.get('fp8_expert_calls_not_replays',0),'Actual separate source-FP8 expert consumption required on all ranks')
   require(counters.get('packet_expert_calls_not_replays',0)>startc.get('packet_expert_calls_not_replays',0),'Actual packet expert consumption on all ranks')
   selections=final[r]['packet4567']['selections']
   require(any(v['calls']>=2 and v['path']=='packet'for v in selections.values()),'First/repeated packet selection witnessed')
   paths.append(dict(rank=r,packet_prepare_delta=packet_delta,fp8_prepare_delta=fp8_delta,selections=selections))
  write(out/'packet-activation.json',dict(passed=True,all4_paths=paths,unknown_rows_permanent_BF16=True,source_fp8_model_activation_qualified=all(x['fp8_prepare_delta']>0 for x in paths)))
  require(identity.snapshot(d,live=True)==before,'Bound current service/source/PID changed');require(pin_tree(ORACLE)==reference_pins,'Historical oracle mutated')
  for p,h in stable_pins.items():require(sha(p)==h,'Historical stable receipt/output mutated')
  summary.update(passed=True,complete=True,requests=dict(target=8,mixed_output=8,balanced_output=8,sharedfs=16),crossstable_fullvocab_limits=dict(relative_l2_max=.03,cosine_min=.999),full_output128_repeat_and_stable1715_equal=True,all4_bothlane_balanced_activation=True,actual_all4_bothlane_counters=counters,sharedfs16_crossrank_full32_output_passed=shared['passed'],actual_tiled_callback_growth=growth,current_identity=before,original_failure_receipts_untouched=True,balanced_full_logits_cross_reference_qualified=False)
  write(out/'complete.json',summary);print(json.dumps(summary),flush=True)
 except BaseException as e:
  summary.update(error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc());write(out/'failure.json',summary);raise

if __name__=='__main__':main()
