"""Original native16request gate, exact PV identity and allrank loaded factory."""
import argparse,json,sys,types
from pathlib import Path
from pvchild.contracts import W,PARENT,PACKAGE,WORKER,MODULE,GATE_SHA,verify,sha,require
import build_config
OLD='nativedbo.worker.NativeDBOWorker'
VERIFY="verify(env['TASK4_NATIVE_DBO_SHA256'])"
def adapt(raw):
 require(raw.count(OLD)==2 and raw.count(VERIFY)==1 and raw.count('pool.submit(item)')==1,'Exact original native controller anchors')
 changed=raw.replace(OLD,WORKER).replace(VERIFY,"verify(env['TASK4_NATIVE_PV_SHA256'])",1).replace('pool.submit(item)','pool.submit(submit,item)',1)
 require(changed.replace(WORKER,OLD).replace("verify(env['TASK4_NATIVE_PV_SHA256'])",VERIFY,1).replace('pool.submit(submit,item)','pool.submit(item)',1)==raw,'Only exact identity/submit fixes')
 return changed
def check(row,directory):
 s=row['native_pv'];require(s['active']and s['qualification_status_ok']and s['module_loaded']and s['factory_identity_intact']and s['stats']['factory_calls']>0 and s['module_name']==MODULE and s['gate_sha256']==GATE_SHA and s['rank']==row['rank']and s['generation']==directory.name,'All4 actual loaded nativePV factory identity')
def run(directory,fixture):
 summary=dict(passed=False,formal_eligible=False,raw_retained=True)
 try:
  cfg=json.loads((directory/'effective-config.json').read_text());e=cfg['environment']
  def build(run,*args):return build_config.build(run,Path(e['TASK4_STABLE_CUTOFF_GATE']),Path(e['TASK4_STABLE_DECODE_GATE']),Path(e['TASK4_EP_DIAG_FC1_GATE']),Path(e['TASK4_MOE_ADMISSION_RECEIPT']))
  require(cfg==build(directory.name),'Exact PV config');own=verify(e['TASK4_NATIVE_PV_SHA256'])
  locked=json.loads((directory/'source-manifest.json').read_text())
  for p,h in own.items():require(locked.get(p)==h and sha(p)==h,'PV launch source drift '+p)
  raw=(PARENT/'run_gate.py').read_text();m=types.ModuleType('_pv_original_native_gate');m.__file__=str(PARENT/'run_gate.py');exec(compile(adapt(raw),m.__file__,'exec'),m.__dict__)
  m.WORKER=WORKER;m.PACKAGE=PACKAGE;m.verify=verify;original_load=m.load
  def load(name,path):return types.SimpleNamespace(build=build)if name=='_native_dbo_current_build'else original_load(name,path)
  m.load=load;original=m.statuses;stages={}
  def statuses(d,label):
   rows=original(d,label)
   for row in rows:check(row,d)
   stages[label]=rows;return rows
  m.statuses=statuses;m.run(directory,fixture)
  identity=[]
  for rank in range(4):
   a=stages['initial'][rank]['native_pv'];b=stages['output2'][rank]['native_pv'];require(a['factory_function_id']==b['factory_function_id'],'Factory replaced during actual requests');identity.append(dict(rank=rank,module=MODULE,factory_function_id=b['factory_function_id'],factory_calls=b['stats']['factory_calls']))
  summary.update(passed=True,complete=True,original16_requests=True,all4_native_pv_loaded=identity,numerical_limits=dict(relative_l2_max=.03,cosine_min=.999),long_output1024_qualified=False,prefix_qualified=False,formal_qualified=False)
  with(directory/'native-pv-controller-complete.json').open('x')as f:json.dump(summary,f,indent=2)
 except BaseException as error:
  summary.update(error_type=type(error).__name__,error=str(error))
  with(directory/'native-pv-controller-failure.json').open('x')as f:json.dump(summary,f,indent=2)
  raise
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--service-dir',type=Path);p.add_argument('--fixture',type=Path,default=W/'configs/k6-quality-prompts-20261130T1014.json');a=p.parse_args()
 if not a.run:print(json.dumps(dict(run=False,GPU_used=False,network=False,formal_eligible=False)))
 else:require(a.service_dir is not None,'Explicit ownedREADY service');run(a.service_dir.resolve(),a.fixture.resolve())
