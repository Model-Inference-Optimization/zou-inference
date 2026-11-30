#!/usr/bin/env python3
"""Recompute Prose cohort metrics from raw official artifacts; no inference."""
import argparse,json,math
from pathlib import Path
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('directory',type=Path)
a=ap.parse_args();d=json.loads((a.directory/'result.json').read_text())
rows=[json.loads(l) for l in (a.directory/'requests.jsonl').read_text().splitlines() if l.strip()]
assert d['benchmark']['profile']=='prose-v1'
assert d['benchmark']['profile_sha256']=='6f0866116544c8504fb9d3ade43a29854172a2a21af660d24b0c70212b363af0'
assert d['benchmark']['runner_sha256']=='6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392'
assert d['benchmark']['assets_sha256']['prose/suite.jsonl']=='51a9a7fbc18ce21a79ac0bf197ca5a268ef7811f354fbb3979355ade28b33f6c'
out=[]
for point in d['points']:
 f=[r for r in rows if r.get('measured') is True and r['point']==point['load']]
 n=[r for r in rows if r.get('measured') is False and r['point']==point['load']]
 ok=[r for r in f if r.get('http_status')==200 and not r.get('error')]
 assert len(f)==point['requests_sent'] and len(ok)==point['requests_ok']
 assert all(r['out_tokens']==r['target_osl'] for r in ok)
 duration=max(r['start']+r['e2e'] for r in f)-min(r['start'] for r in f)
 tokens=sum(r['out_tokens'] for r in ok)
 assert math.isclose(tokens/duration,point['agg']['output_tps'],rel_tol=1e-12)
 known=all(r.get('window_out_tokens') is not None for r in ok)
 cache=all(r.get('cache_usage_known') for r in ok)
 window=sum(r['window_out_tokens'] for r in ok)/d['request']['duration_s'] if known else None
 if window is not None:assert math.isclose(window,point['agg']['output_tps_window'],rel_tol=1e-12)
 out.append({'load':point['load'],'formal':len(f),'success':len(ok),'nonmeasured':len(n),
  'formal_errors':len(f)-len(ok),'nonmeasured_errors':sum(r.get('http_status')!=200 or bool(r.get('error')) for r in n),
  'output_tokens':tokens,'complete_cohort_s':duration,'output_tps':tokens/duration,
  'output_tps_window':window,'cache_usage_known':cache,'zero_cache_established':cache and all(r['cached_tokens']==0 for r in ok)})
print(json.dumps({'points':out,'gpu_initialized':False,'model_quality_equivalence_established':False},indent=2))
