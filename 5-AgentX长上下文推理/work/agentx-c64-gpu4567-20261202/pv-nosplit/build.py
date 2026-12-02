"""Exact explicit no-split BF16 parent plus original nativePV only."""
import argparse,copy,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent;N=ROOT.parent;T=N.parents[1];W=T/'work/agentx-c64-gpu0123-20261130';PV=W/'ep-native-pv-v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(parent,run):
 assert parent.resolve()==N/'nosplit/configs/agentx-2000-nosplit4567-20261202-01.json'
 p=json.loads(parent.read_text());c=copy.deepcopy(p);e=c['environment'];a=c['argv'];prior=c['id']
 assert e['TASK4_NO_SPLIT']=='1'and e['CUDA_VISIBLE_DEVICES']=='4,5,6,7'and c['gpu_ids']==[4,5,6,7]
 assert a[a.index('--worker-extension-cls')+1]=='raggedoff.worker.PrefillNoRaggedWorker'
 assert not any(e.get(k)for k in('TASK4_NATIVE_RAGGED','TASK4_NATIVE_PV','TASK4_PACKET_DBO','TASK4_PACKET4567_SHA256'))
 assert re.fullmatch(r'agentx-2000-pvnosplit4567-[A-Za-z0-9_-]+',run)
 c['id']=run;a[1]=str(ROOT/'entry.py');a[a.index('--worker-extension-cls')+1]='pv4567.worker.NativePVNoSplitWorker'
 e['PYTHONPATH']=str(ROOT)+':'+str(PV)+':'+str(T/'runtime/patches')+':'+e['PYTHONPATH']
 e.update(TASK4_PV4567_SHA256=sha(ROOT/'manifest.json'),TASK4_NATIVE_PV='1',TASK4_NATIVE_PV_SHA256=sha(PV/'manifest.json'),TASK4_ATTENTION_NATIVE_LOAD='1',TASK4_ATTENTION_NATIVE_GATE=str(T/'results/attention-native-load-screen-20261121T080326Z/gate.json'))
 for k,v in list(e.items()):
  if isinstance(v,str):e[k]=v.replace(prior,run)
 for i,v in enumerate(a):
  if isinstance(v,str):a[i]=v.replace(prior,run)
 c['tmpfs_candidate']['root']=c['tmpfs_candidate']['root'].replace(prior,run)
 c['pv4567']=dict(parent=str(parent),parent_sha256=sha(parent),no_split=True,ragged=False,packet=False,nativePV=True,model_qualified=False,formal_eligible=False,original_cache_router_scheduler=True)
 c['device_migration']['source_registry']=str(ROOT/'device-sources.json');return c
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert a.output.resolve().parent==ROOT/'configs'
 with a.output.open('x')as f:json.dump(build(a.parent.resolve(),a.run_id),f,indent=2)
