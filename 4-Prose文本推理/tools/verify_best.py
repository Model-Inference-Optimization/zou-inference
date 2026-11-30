#!/usr/bin/env python3
"""Verify saved best Prose evidence; this does not waive strict job acceptance."""
import hashlib,json,math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_result import audit_directory
root=Path(__file__).resolve().parents[1]
best=json.loads((root/'best-result.json').read_text())
folder=root/'archive/task7/results/prose-c64-20261130/tp4-ep4-k2-simple16/official/prose-v1'
report=audit_directory(folder,['concurrency=64'])
point,=report['points']
def require(test,message):
    if not test:raise SystemExit(message)
for file,key in [('result.json','result_sha256'),('requests.jsonl','requests_sha256')]:
    require(hashlib.sha256((folder/file).read_bytes()).hexdigest()==best[key],file+' SHA mismatch')
for key,value in [('formal',390),('success',390),('formal_errors',0),('nonmeasured',68),('nonmeasured_errors',1),('output_tokens',115591)]:
    require(point[key]==value,'Saved count differs: '+key)
require(math.isclose(point['output_tps_window'],101552/120,rel_tol=1e-12),'Window differs')
require(math.isclose(point['output_tps'],115591/133.997909761,rel_tol=1e-12),'Complete throughput differs')
require(point['cache_usage_known'] and not point['zero_cache_established'],'Cache known/nonzero differs')
rows=[json.loads(line) for line in (folder/'requests.jsonl').read_text().splitlines() if line.strip()]
formal=[r for r in rows if r['measured'] is True]
require(sum(r['in_tokens'] for r in formal)==4704452 and sum(r['cached_tokens'] for r in formal)==3580160,'Cache/input sum differs')
require(not report['accepted'],'Historical warmup failure must remain rejected by strict acceptance')
require(report['validation_errors']==['concurrency=64: formal or nonmeasured request failed the stream/usage/exact-output contract'],'Unexpected additional validation error')
require(best['repeat_verified'] is False and best['full_model_quality_verified'] is False,'Qualification boundary differs')
print(json.dumps({'saved_evidence_matches':True,'strict_whole_job_accepted':False,'formal_success':390,'formal_errors':0,'nonmeasured_errors':1,'window_output_tokens':101552,'window_seconds':120,'output_tps_window':point['output_tps_window'],'output_tps_complete':point['output_tps'],'cache_hit':3580160/4704452,'GPU_probed':False,'new_measurement':False,'full_model_quality_verified':False},indent=2))
