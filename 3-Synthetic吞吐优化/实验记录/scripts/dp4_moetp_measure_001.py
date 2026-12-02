from pathlib import Path
import json,time,urllib.request,subprocess,os
R=Path(__file__).resolve().parents[1];ID='dp4-moe-tp4-native-001';O=R/'results'/ID;launch=json.loads((O/'launch.json').read_text());end=time.monotonic()+1800
while time.monotonic()<end:
 assert Path('/proc',str(launch['pid'])).exists()
 s=(O/'service.log').read_text(errors='replace');assert 'Engine core initialization failed' not in s,'startupfailed'
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=3) as f:assert f.status==200
  break
 except OSError:time.sleep(5)
else:raise RuntimeError('readydeadline')
req=urllib.request.Request('http://127.0.0.1:18011/collective_rpc',data=json.dumps({'method':'moetp_metadata','args':['startup-001'],'kwargs':{},'timeout':180}).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=220) as f:response=json.loads(f.read())
(O/'metadata-rpc.json').write_text(json.dumps(response,indent=2));records=[]
for rank in range(4):
 m=json.loads((O/'metadata-startup-001'/f'rank{rank}.json').read_text());assert m['rank']==m['physical_gpu']==rank and (m['dp'],m['tp'])==(4,1) and m['graphs'] and m['layers']==[0,43]
 assert m['backends'] and all((b['tp'],b['dp'],b['ep'],b['localE'],b['I'],b['useEP'])==(4,4,1,256,512,False) and b['class']=='B12xExperts' and b['quant']=='w4a8_mx' for b in m['backends'])
 records.append({'rank':rank,'loadedGiB':m['loadedGiB'],'KVGiB':m['KVGiB'],'MoE_TP':4,'attention_TP':1})
(O/'metadata-summary.json').write_text(json.dumps({'passed':True,'records':records},indent=2));print('METADATA',json.dumps(records),flush=True)
p=subprocess.run(['python3','-B',str(R/'scripts/dp4_moetp_canary_001.py'),ID],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(O/'canary-controller.log').write_text(p.stdout);print(p.stdout[-1800:],flush=True);assert p.returncode==0
p=subprocess.run(['python3','-B',str(R/'scripts/bench_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert p.returncode==0
p=subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert p.returncode==0
