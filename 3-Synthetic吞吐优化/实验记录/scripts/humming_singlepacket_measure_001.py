from pathlib import Path
import json,time,subprocess,urllib.request
R=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127');ID='humming-singlepacket-cohort-001';D=R/'results'/ID
pid=json.loads((D/'launch.json').read_text())['pid']
for attempt in range(240):
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=3) as f:assert f.status==200
  break
 except OSError:
  if not Path('/proc',str(pid)).exists():raise RuntimeError('owned service exited')
  if attempt%6==0:
   lines=(D/'service.log').read_text(errors='replace').splitlines();print(json.dumps({'phase':'starting','attempt':attempt,'tail':lines[-3:]}),flush=True)
  time.sleep(5)
else:raise RuntimeError('startup deadline')
req=urllib.request.Request('http://127.0.0.1:18011/collective_rpc',data=json.dumps({'method':'humming_metadata','args':['startup001'],'kwargs':{}}).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=120) as f:rpc=f.read()
(D/'metadata-rpc-startup001.json').write_bytes(rpc)
for rank in range(4):
 p=D/'metadata-startup001'/f'rank{rank}.json';m=json.loads(p.read_text());assert m['rank']==m['physical_gpu']==rank and (m['tp'],m['dp'],m['ep'])==(1,4,4) and m['graphs'] and m['layers']==[0,43]
 assert len(m['backends'])==43
 for b in m['backends']:
  assert b['class']=='HummingGroupedExperts' and (b['localE'],b['globalE'],b['I'],b['topk'])==(64,256,2048,6) and b['useEP'] and b['clamp']==10.
  assert len(b['owned_global_experts'])==64
  for c in b['humming_configs'].values():assert c['input_group']==c['weight_group']==32 and c['num_experts']==64
print(json.dumps({'actual_all4ranks_43layers_Humming_MXFP8_verified':True}),flush=True)
def prequant_meta(label,require_live):
 req=urllib.request.Request('http://127.0.0.1:18011/collective_rpc',data=json.dumps({'method':'humming_singlepacket_metadata','args':[label],'kwargs':{}}).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=120) as f:rpc=f.read()
 (D/('singlepacket-rpc-'+label+'.json')).write_bytes(rpc)
 for rank in range(4):
  m=json.loads((D/('singlepacket-metadata-'+label)/f'rank{rank}.json').read_text())
  assert m['rank']==rank and m['target_layer_indices']==list(range(43)) and m['actual_instance_count']>=43
  for l in m['layers']:
   assert l['quant_identity'] and l['pf_class'].endswith('HummingSinglePacketPrepareFinalize')
   if require_live:
    obs=l['quant_observed'];cnt=l['python_calls_not_graph_replays']
    assert obs['dispatch_dtype']=='torch.uint8' and obs['restored_dtype']=='torch.float8_e4m3fn' and obs['scale_dtype']=='torch.int32' and obs['local_capacity']==8576
    assert cnt.get('singlepacket_async_eager_python_calls',0)+cnt.get('singlepacket_fallback_async_python_calls',0)>0
  if require_live:assert any(l['python_calls_not_graph_replays'].get('singlepacket_async_eager_python_calls',0)>0 for l in m['layers'])
 print(json.dumps({'prequant_metadata':label,'all4ranks43layers':True,'live_eager_required':require_live}),flush=True)
prequant_meta('startup001',False)
subprocess.run(['python3','-B',str(R/'scripts/short_context_canary_001.py'),ID],check=True,cwd=R)
summary=json.loads((D/'short-context-canary-001/summary.json').read_text());assert summary['passed_smoke'] and summary['requests']==74
prequant_meta('canary001',True)
subprocess.run(['python3','-B',str(R/'scripts/bench_c64.py'),ID,'synthetic-c64-01'],check=True,cwd=R)
subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),ID,'synthetic-c64-01'],check=True,cwd=R)

prequant_meta('formal001',True)
