"""Clone exact current baseline with packet-only mathematical delta; no launch."""
import argparse,copy,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent;N=ROOT.parent;T=N.parents[1]
W=T/'work/agentx-c64-gpu0123-20261130';PY='/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(parent,run,operator_gate):
 assert parent.resolve()==N/'nosplit/configs/agentx-2000-nosplit4567-20261202-01.json','Exact current no-split baseline parent'
 p=json.loads(parent.read_text());c=copy.deepcopy(p);e=c['environment'];a=c['argv']
 assert c['gpu_ids']==[4,5,6,7]and e['CUDA_VISIBLE_DEVICES']=='4,5,6,7'
 assert a[a.index('--worker-extension-cls')+1]=='raggedoff.worker.PrefillNoRaggedWorker'
 assert e.get('TASK4_NO_SPLIT')=='1'and Path(a[1])==N/'nosplit/entry.py','Actual explicit no-split parent required'
 assert not any(e.get(k)for k in('TASK4_NATIVE_RAGGED','TASK4_NATIVE_PV','TASK4_ATTENTION_NATIVE_LOAD'))
 assert re.fullmatch(r'agentx-2000-packetnosplit4567-[A-Za-z0-9_-]+',run)
 prior=c['id'];c['id']=run;a[1]=str(ROOT/'entry.py');a[a.index('--worker-extension-cls')+1]='packet4567.worker.Packet4567Worker'
 e['PYTHONPATH']=str(ROOT)+':'+str(W/'ep-packet-dbo-v4')+':'+e['PYTHONPATH']
 e['TASK4_PACKET4567_SHA256']=sha(ROOT/'manifest.json');e['TASK4_PACKET_DBO_SHA256']=sha(W/'ep-packet-dbo-v4/manifest.json');e['TASK4_PACKET_OPERATOR_GATE']=str(operator_gate)
 # Exact whole-string run path substitution only; no scheduler/cache policy value changes.
 for k,v in list(e.items()):
  if isinstance(v,str):e[k]=v.replace(prior,run)
 for i,v in enumerate(a):
  if isinstance(v,str):a[i]=v.replace(prior,run)
 if 'tmpfs_candidate'in c:c['tmpfs_candidate']['root']=c['tmpfs_candidate']['root'].replace(prior,run)
 c['packet4567']=dict(parent=str(parent),parent_sha256=sha(parent),admitted_row_range=[1,34304],out_of_range_rows='permanent_native_BF16',ragged=False,PV=False,qualification=False,formal_eligible=False,operator_gate=str(operator_gate),requires_fresh_operator_and_model_gate=True,original_cache_router_scheduler=True,no_split=True,parent_hook=str(N/'nosplit/no_split.py'))
 c['device_migration']['source_registry']=str(ROOT/'device-sources.json');return c
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--operator-gate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 assert a.output.resolve().parent==ROOT/'configs'
 with a.output.open('x')as f:json.dump(build(a.parent.resolve(),a.run_id,a.operator_gate.resolve()),f,indent=2)
