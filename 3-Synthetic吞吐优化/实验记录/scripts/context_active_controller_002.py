from pathlib import Path
import json,time,urllib.request,subprocess,sys,hashlib,traceback
R=Path(__file__).resolve().parents[1];ID='context-active-001';O=R/'results'/ID
pid=json.loads((O/'launch.json').read_text())['pid']
end=time.monotonic()+900
while time.monotonic()<end:
 assert Path('/proc',str(pid)).exists(),'Owned process exited'
 s=(O/'service.log').read_text(errors='replace')
 if 'Engine core initialization failed' in s:raise RuntimeError('Startup failed')
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=3) as f:assert f.status==200
  break
 except OSError:time.sleep(5)
else:raise RuntimeError('Readinessdeadline')
def rpc():
 q=urllib.request.Request('http://127.0.0.1:18011/collective_rpc',data=json.dumps({'method':'dspark_context_status','args':[],'kwargs':{}}).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(q,timeout=60) as f:return json.load(f)
a=rpc();(O/'context-status-before-002.json').write_text(json.dumps(a,indent=2))
rs=a['results'];assert len(rs)==1 and rs[0]['physical_gpu']==0 and all(x['installed'] and x['admission']['admitted'] for x in rs);assert (O/'service.log').read_text(errors='replace').count('[context-active] ')==4
print('Fourworkerstartupinstalls; APIreturnsprimaryDPonly; starting74realrequestcanary',flush=True)
p=subprocess.run(['python3','-B',str(R/'scripts/mixed_correctness_gate_20261129.py'),ID],cwd=R)
assert p.returncode==0,'Actualmodelcanaryfailed'
b=rpc();(O/'context-status-after-002.json').write_text(json.dumps(b,indent=2))
rs=b['results'];totals={k:sum(x['counters'].get(k,0) for x in rs) for k in ('calls','native_fallback','compacted_calls','saved_projection_rows','native_overflow_rows','compact_overflow_rows')}
assert totals['compacted_calls']>0 and totals['saved_projection_rows']>0,('Candidate did not activate',totals)
reference=R/'results/context-alias-001/mixed-correctness-01';candidate=O/'mixed-correctness-01'
comparisons=[]
for p in sorted(candidate.glob('*/*.json')):
 if not p.stem.isdigit():continue
 rel=p.relative_to(candidate);a=json.loads((reference/rel).read_text());b=json.loads(p.read_text())
 assert 'error' not in a and 'error' not in b
 aa=a['response']['choices'][0]['token_ids'];bb=b['response']['choices'][0]['token_ids']
 pref=next((i for i,(x,y) in enumerate(zip(aa,bb)) if x!=y),min(len(aa),len(bb)))
 comparisons.append({'file':str(rel),'tokens':len(bb),'exact':aa==bb,'common_prefix':pref,'positions_equal':sum(x==y for x,y in zip(aa,bb))})
assert len(comparisons)==74
report={'smoke_passed':True,'activation':totals,'requests':74,'exact_requests':sum(x['exact'] for x in comparisons),'comparisons':comparisons,'model_equivalence_proven':False,'status_scope':'primary DP rank0; four installs observed in startup log','formal_bench':False}
with (O/'canary-comparison.json').open('x') as f:json.dump(report,f,indent=2)
print(json.dumps({k:v for k,v in report.items() if k!='comparisons'}),flush=True)
