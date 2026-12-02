from pathlib import Path
import json,time,urllib.request,subprocess,os,hashlib
R=Path(__file__).resolve().parents[1];ID='true-replicas-dp2ep2-k4-001';O=R/'results'/ID
launch=json.loads((O/'launch.json').read_text());end=time.monotonic()+1500
def call(port,path,body=None):
 req=urllib.request.Request(f'http://127.0.0.1:{port}'+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=180) as f:
  raw=f.read();return json.loads(raw) if raw else {}
while time.monotonic()<end:
 for row in launch['children']:
  assert Path('/proc',str(row['pid'])).exists(),'Owned child exited'
 for i in range(2):
  s=(O/f'replica{i}/service.log').read_text(errors='replace');assert 'Engine core initialization failed' not in s,'startup failed'
 try:call(18011,'/health');break
 except OSError:time.sleep(5)
else:raise RuntimeError('readiness deadline')
records=[]
for i in range(2):
 raw=call(18021+i,'/collective_rpc',{'method':'dp2ep2_metadata','args':['startup-001'],'kwargs':{},'timeout':180})
 (O/f'replica{i}/metadata-rpc.json').write_text(json.dumps(raw,indent=2))
 for j in range(2):
  p=O/f'replica{i}/metadata-startup-001/dp{j}.json';m=json.loads(p.read_text())
  assert (m['tp_world'],m['dp_world'],m['pp_world'])==(1,2,1) and m['physical_gpu']==2*i+j and m['dp_rank']==j
  assert m['graph_captured'] and (m['start_layer'],m['end_layer'])==(0,43)
  assert m['available_KV_bytes']>=2*1024**3 and m['backends'] and all(b['tp']==1 and b['dp']==b['ep']==2 and b['use_ep'] and b['sp']==1 and b['localE']==128 and b['globalE']==256 and b['class']=='DPPairB12xEPExperts' and not b['pf_reduced'] and not b['skip_final_AR'] and b['quant']=='w4a8_mx' for b in m['backends'])
  records.append({'replica':i,'tp':j,'pid':m['pid'],'physical_gpu':m['physical_gpu'],'loadedGiB':m['loaded_bytes']/1024**3,'KVGiB':m['available_KV_bytes']/1024**3,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
observed={int(x) for x in subprocess.check_output(['nvidia-smi','-i','0,1,2,3','--query-compute-apps=pid','--format=csv,noheader'],text=True).split()};assert observed=={r['pid'] for r in records}
(O/'metadata-startup-001-summary.json').write_text(json.dumps({'passed':True,'native_DP2_EP2_groups':True,'records':records},indent=2));print('METADATA',json.dumps(records),flush=True)
p=subprocess.run(['python3','-B',str(R/'scripts/dp2ep2_replicas_qualify_001.py'),'canary'],cwd=R);assert p.returncode==0,'canary failed'
print('Native operators and smoke passed; official unchanged bench next',flush=True)
p=subprocess.run(['python3','-B',str(R/'scripts/bench_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert p.returncode==0
p=subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert p.returncode==0
