"""Recompute both official C64 throughput metrics from retained raw requests."""
from pathlib import Path
import sys,json,hashlib,math
ROOT=Path("/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127")
def audit(service,round_name):
 d=ROOT/"results"/service/round_name
 a=json.loads((d/"result.json").read_text());p=a["points"][0]
 assert a["valid"] and json.loads((d/"terminal-status.json").read_text())["status"]=="completed"
 assert a["benchmark"]["runner_sha256"]=="6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392"
 assert a["benchmark"]["profile_sha256"]=="827e3f91f5f3279efe253243364a38c836112fe48f501eb1f48aa045024cbaaf"
 rows=[json.loads(x) for x in (d/"requests.jsonl").read_text().splitlines()]
 formal=[x for x in rows if x.get("measured")]
 ok=[x for x in formal if not x.get("err")];err=[x for x in formal if x.get("err")]
 assert len(ok)==p["requests_ok"] and len(err)==p["requests_err"]
 assert all(x["output_usage_known"] and x["input_usage_known"] and x["cache_usage_known"] for x in ok)
 assert all(x["in_tokens"]==4100 and x["out_tokens"]==1024 and x["cached_tokens"]==0 for x in ok)
 assert all(x.get("window_out_tokens") is not None for x in ok)
 span=max(x["start"]+x["e2e"] for x in formal)-min(x["start"] for x in formal)
 complete=sum(x["out_tokens"] for x in ok)/span
 window=sum(x["window_out_tokens"] for x in ok)/a["request"]["duration_s"]
 assert math.isclose(complete,p["agg"]["output_tps"],rel_tol=1e-8)
 assert math.isclose(window,p["agg"]["output_tps_window"],rel_tol=1e-8)
 manifest=json.loads((d/"artifact-manifest.json").read_text());assert len(manifest)==8
 for x in manifest:assert hashlib.sha256((d/x["name"]).read_bytes()).hexdigest()==x["stored_sha256"]
 report=dict(service=service,round=round_name,job=json.loads((d/"submission.json").read_text())["job_id"],
  window_tps=window,complete_tps=complete,ok=len(ok),err=len(err),
  warmup_err=sum(bool(x.get("err")) for x in rows if not x.get("measured")),
  input_tokens=[4100],output_tokens=[1024],cache_tokens=0,artifact_hashes_verified=True,
  ttft_mean_ms=p["dist"]["ttft"]["mean"]*1000,ttft_p95_ms=p["dist"]["ttft"]["p"]["p95"]*1000,
  tpot_mean_ms=p["dist"]["tpot"]["mean"]*1000,e2e_p95_s=p["dist"]["e2e"]["p"]["p95"],
  runner=a["benchmark"]["runner_sha256"])
 target=d/"accounting-verified.json"
 if not target.exists():
  with target.open("x") as f:json.dump(report,f,indent=2)
 return report
if __name__=="__main__":
 print(json.dumps(audit(sys.argv[1],sys.argv[2]),indent=2))
