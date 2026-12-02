from pathlib import Path
import datetime,json,time,urllib.request,os
R=Path(__file__).resolve().parents[1]
O=R/'results/pp4-k4-stagger-002'
pid=json.loads((O/'launch.json').read_text())['pid']
end=time.monotonic()+900
while time.monotonic()<end:
 assert Path('/proc',str(pid)).exists(),'PP root exited'
 text=(O/'service.log').read_text(errors='replace')
 if 'Engine core initialization failed' in text:raise RuntimeError('PP startup failed; retained service.log')
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=3) as f:assert f.status==200
  break
 except OSError:time.sleep(5)
else:raise RuntimeError('PP readiness deadline')
with urllib.request.urlopen('http://127.0.0.1:18011/metrics',timeout=5) as f:s=f.read().decode()
idle=[l for l in s.splitlines() if l.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
assert len(idle)==2 and all(float(l.split()[-1])==0 for l in idle),idle
(O/'metadata-idle-before.txt').write_text(s)
req=urllib.request.Request('http://127.0.0.1:18011/collective_rpc',data=json.dumps({'method':'pp_native_metadata','args':['startup-001'],'kwargs':{}}).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=120) as f:response=json.load(f)
with (O/'metadata-startup-001-rpc.json').open('x') as f:json.dump(response,f,indent=2)
records=[]
for rank in range(4):
 d=json.loads((O/f'metadata-startup-001/rank{rank}.json').read_text());assert d['pp_rank']==rank and d['physical_gpu']==rank
 assert d['group_sizes']['pp']==4 and d['group_sizes']['tp']==1
 assert (d['speculator'] is not None)==(rank==3)
 records.append({'rank':rank,'layers':[d['target']['start_layer'],d['target']['end_layer']],'storage_GiB':d['target']['cuda_unique_storage_bytes']/2**30,'speculator':d['speculator'],'draft':d['draft'] and d['draft']['class'],'graphs':d['graphs']})
with (O/'metadata-startup-001-summary.json').open('x') as f:json.dump(records,f,indent=2)
print(json.dumps({'metadata_passed':True,'ranks':records}),flush=True)
