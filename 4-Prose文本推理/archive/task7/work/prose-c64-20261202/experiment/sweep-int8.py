from experiment import *
import shutil
first=BASE/'ep4-int8-g8-r1';owner=int((W/'int8-model-driver.pid').read_text())
for _ in range(600):
 if (first/'summary.json').exists():break
 p=Path('/proc')/str(owner)
 if not p.exists() or (p/'stat').read_text().split()[2]=='Z':raise RuntimeError('FP8 model arm ended before accepted formal result')
 time.sleep(5)
else:raise RuntimeError('FP8 model observation deadline; do not restart')
initial=json.loads((first/'summary.json').read_text())
assert initial['valid'] and initial['err']==0
if initial['window_tps']>=1000:raise SystemExit('first model controller owns repetitions')
for budget in [6144,8192,3072]:
 wait_idle();settings={'interval':1,'token_budget':budget,'long_prefill_threshold':0,'cache_window':0};save(W/'scheduler.json',settings)
 name='ep4-int8-g8-b'+str(budget)+'-r1';r=BASE/name;r.mkdir(exist_ok=False);save(r/'settings.json',settings)
 value=official(r)
 receipt=Path(str(W/'scheduler.json')+'.applied.json');assert json.loads(receipt.read_text())['settings']==settings;shutil.copy2(receipt,r/'scheduler-applied.json')
 if value['window_tps']>=1000 and value['valid'] and value['err']==0:
  repeats=[]
  for repeat in [2,3]:
   rr=BASE/(name+'-repeat'+str(repeat));rr.mkdir(exist_ok=False);save(rr/'settings.json',settings);repeats.append(official(rr));shutil.copy2(receipt,rr/'scheduler-applied.json')
  save(W/'threshold-candidate.json',{'first':value,'repeats':repeats,'settings':settings,'activation_transport':'INT8 block8'});break
print('INT8_BUDGET_SWEEP_FINISHED',flush=True)
