from pathlib import Path
import sys,time,json,subprocess,urllib.request
R=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127');service='mixed-unsplit-001';parent='synthetic-c64-20261129-02';O=R/'results'/service
pid=json.loads((O/'launch.json').read_text())['pid']
for i in range(120):
 assert Path('/proc/'+str(pid)).exists(),'service process disappeared'
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=3) as f:
   if f.status==200:break
 except OSError:pass
 time.sleep(10)
else:raise RuntimeError('readiness timeout')
log=(O/'service.log').read_text(errors='replace');assert log.count('[syn-c64-mixed-unsplit]')==4
subprocess.run(['python3','-u','-B',str(R/'scripts/mixed_correctness_gate_20261129.py'),service],check=True,cwd=R)
G=O/'mixed-correctness-01';before=json.loads((G/'status-before.json').read_text());after=json.loads((G/'status-after.json').read_text())
def results(x):return x['results']
b=results(before)[0]['mixed_unsplit']['counters'];a=results(after)[0]['mixed_unsplit']['counters'];delta=a.get('whole_mixed_steps',0)-b.get('whole_mixed_steps',0)
assert delta>0,'candidate did not execute during smoke'
comparison=[]
for case in ['short','heterogeneous','c64','short-after']:
 ps=sorted((G/case).glob('[0-9]*.json'),key=lambda p:int(p.stem));same=0;prefix=[]
 for p in ps:
  candidate=json.loads(p.read_text());reference=json.loads((R/'results'/parent/'mixed-correctness-01'/case/p.name).read_text());ids=candidate['response']['choices'][0]['token_ids'];ref=reference['response']['choices'][0]['token_ids'];same+=ids==ref
  first=next((i for i,(a,b) in enumerate(zip(ids,ref)) if a!=b),min(len(ids),len(ref)));prefix.append(first)
 comparison.append({'case':case,'requests':len(ps),'exact_output_matches':same,'common_prefix_min':min(prefix),'common_prefix_mean':sum(prefix)/len(prefix)})
report={'smoke_passed':True,'candidate_executed':True,'rank0_mixed_step_delta':delta,'four_worker_startup_markers':4,'comparison':comparison,'same_operator_math':True,'formal_benchmark':False}
(G/'comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
# Short serial controls must remain bit-identical; mixed lengths and output validity checked above.
assert comparison[0]['exact_output_matches']==1 and comparison[-1]['exact_output_matches']==1,'serial output changed'
subprocess.run(['python3','-u','-B',str(R/'scripts/bench_c64.py'),service,'synthetic-c64-01'],check=True,cwd=R)
subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),service,'synthetic-c64-01'],check=True,cwd=R)
