#!/usr/bin/env python3
"""Verify the completed K5 C64 source closure and raw accounting, CPU only."""
import argparse,hashlib,importlib.util,json,math
from pathlib import Path
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('agentx_base_archive',P/'verify_archive.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
NAME='agentx-2000-combo-v2-20261130T042707Z-f4677608'
JOB='fe0ec023a6ce444d9307c1bd3cfc0c7e'
ARTIFACTS=frozenset(['result.json','runner.json','requests.jsonl','runner.log','report.html','chart.png','config.toml','benchmark.json'])
def verify(root,task3=base.TASK3,dependencies=False):
 root=Path(root).resolve();parent=base.verify_archive(root,task3,dependencies=dependencies)
 doc=json.loads((root/'latest-source-closure.json').read_text());native=[]
 for item in doc['files']:
  p=base.inside(root,item['path'])
  if not p.is_file() or base.digest(p)!=item['sha256'] or p.stat().st_size!=item['bytes']:raise ValueError('Latest source drift '+item['path'])
  src=Path(item['source'])
  if src.is_relative_to(base.TASK3):
   if dependencies:
    target=Path(task3)/src.relative_to(base.TASK3)
    if not target.is_file() or base.digest(target)!=item['sha256']:raise ValueError('Native installed dependency differs '+str(src))
   else:native.append(str(src))
 # Keep original K5/worker pins intact, mapping only for this offline audit.
 work=root/'work/agentx-c64-gpu0123-20261130/combo-v2'
 for item in json.loads((work/'bootstrap-source-pins.json').read_text())['files']:
  src=Path(item['path'])
  if item['scope']=='candidate':target=work/src
  elif src.is_relative_to(base.CANONICAL):target=root/src.relative_to(base.CANONICAL)
  elif src.is_relative_to(base.TASK3):
   if not dependencies:continue
   target=Path(task3)/src.relative_to(base.TASK3)
  else:raise ValueError('Unsupported startup pin root')
  if not target.is_file() or base.digest(target)!=item['sha256']:raise ValueError('Startup pin differs '+str(src))
 d=root/'results'/NAME/'agentx-c64-01'
 rows=json.loads((d/'artifact-manifest.json').read_text())
 if {x['name'] for x in rows}!=ARTIFACTS:raise ValueError('Exact eight official artifacts required')
 for row in rows:
  p=d/row['name']
  if p.stat().st_size!=row['bytes'] or base.digest(p)!=row['stored_sha256']:raise ValueError('Official artifact changed '+row['name'])
 result=json.loads((d/'result.json').read_text());point=result['points']
 if len(point)!=1 or point[0]['load']!='concurrency=64':raise ValueError('C64-only latest scope changed')
 b=result['benchmark'];params=b['parameters']
 if b['profile']!='agentx-256k-v1' or b['profile_sha256']!='ffaee4ffce903607faa750dd8d0ab93657395e6f12d8d8fe6e04fe517828d004' or b['runner_sha256']!='6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392':raise ValueError('Official profile/runner changed')
 if params['duration_s']!=1200 or params['concurrency']!=[64] or params['output_mode']!='exact' or params['seed']!=42:raise ValueError('Formal contract changed')
 ledger=[json.loads(l) for l in (d/'requests.jsonl').read_text().splitlines() if l.strip()]
 formal=[r for r in ledger if r.get('measured') is True];warm=[r for r in ledger if r.get('measured') is False]
 def ok(r):return r.get('http_status')==200 and not r.get('err') and not r.get('error') and r.get('finish') and r.get('out_tokens')==r.get('target_osl') and not r.get('overflow')
 if len(formal)!=2146 or not all(ok(r) for r in ledger):raise ValueError('Request counts/failures/exact output changed')
 for r in formal:
  if not all(r.get(k) is True for k in ['input_usage_known','output_usage_known','cache_usage_known']) or not isinstance(r.get('window_out_tokens'),int):raise ValueError('Unknown usage/cutoff')
 tok=sum(r['window_out_tokens'] for r in formal);full=sum(r['out_tokens'] for r in formal)
 wall=max(r['start']+r['e2e'] for r in formal)-min(r['start'] for r in formal)
 if tok!=1741938 or not math.isclose(tok/1200,point[0]['agg']['output_tps_window'],rel_tol=1e-12) or not math.isclose(full/wall,point[0]['agg']['output_tps'],rel_tol=1e-12):raise ValueError('Raw accounting differs')
 return {'passed':True,'archive':parent,'latest_closure_files':len(doc['files']),'native_dependencies_deferred':native,'job_id':JOB,'scope':'C64 only; not five-level acceptance','formal_success':len(formal),'nonmeasured_success':len(warm),'formal_failures':0,'nonmeasured_failures':0,'window_tokens':tok,'window_tok_s':tok/1200,'complete_tok_s':full/wall,'GPU_probed':False,'container_built':False,'quality_equivalence':False}
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=P.parent);p.add_argument('--task3-root',type=Path,default=base.TASK3);p.add_argument('--dependencies',action='store_true');a=p.parse_args();print(json.dumps(verify(a.root,a.task3_root,a.dependencies),indent=2))
