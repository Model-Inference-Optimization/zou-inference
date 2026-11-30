"""Independently audit the fixed task3 C128 timing/token/data contract."""
import argparse,hashlib,json,math
from pathlib import Path
ap=argparse.ArgumentParser()
ap.add_argument("run",type=Path);ap.add_argument("--reference",type=Path,required=True)
ap.add_argument("--output",type=Path)
a=ap.parse_args()
def read(p):return json.loads(p.read_text())
rows=read(a.run/"formal-records.json")
summary=read(a.run/"summary.json")
config=read(a.run/"run-config.json")
refconfig=read(a.reference/"run-config.json")
manifest=read(a.run/"workload-manifest.json")
refmanifest=read(a.reference/"workload-manifest.json")
pairs={(r["history_id"],r["request_ordinal"]) for r in rows}
expected={(i,j) for i in range(128) for j in range(2)}
prompt_hashes={(r["history_id"],i):h for r in refmanifest["histories"]
                for i,h in enumerate(r["formal_prompt_sha256"])}
wall=summary["formal_wall_seconds"]
events=sorted((t,delta) for r in rows for t,delta in
              [(r["started_offset_s"],1),(r["finished_offset_s"],-1)])
n=peak=0
for t,delta in events:n+=delta;peak=max(peak,n)
count=sum(r["completion_tokens"] for r in rows if not r.get("error") and r["http_status"]==200)
checks={
 "requests_256":len(rows)==256 and summary["planned_requests"]==256 and summary["recorded_requests"]==256,
 "exact_128_histories_and_two_requests":pairs==expected and len(pairs)==len(rows),
 "all_successful":all(r.get("error") is None and r["http_status"]==200 for r in rows),
 "prompt_131072":all(r["prompt_tokens"]==131072 for r in rows),
 "cached_126976":all(r["cached_tokens"]==126976 for r in rows),
 "output_1024":all(r["completion_tokens"]==1024 for r in rows),
 "same_corpus_and_manifest":manifest==refmanifest and config["corpus_sha256"]==refconfig["corpus_sha256"],
 "same_prompts":all(r["prompt_sha256"]==prompt_hashes[r["history_id"],r["request_ordinal"]] for r in rows),
 "same_measurement_sources":config["measurement_source_sha256"]==refconfig["measurement_source_sha256"],
 "client_peak_128":peak==128 and n==0,
 "complete_window":wall>0 and all(0<=r["started_offset_s"]<=r["first_token_offset_s"]<=r["finished_offset_s"]<=wall for r in rows),
 "output_sum":count==262144 and summary["successful_completion_tokens"]==262144,
 "formula_recomputed":math.isclose(count/wall,summary["aggregate_output_tokens_per_second"],rel_tol=1e-12),
 "declared_valid":summary["valid_primary_result"] is True and summary["successful_requests"]==256
}
result={"checks":checks,"all_passed":all(checks.values()),"wall_seconds":wall,
        "output_tps":count/wall,"peak_client_inflight":peak,
        "reference":str(a.reference),"run":str(a.run),
        "model_quality_comparison":"not established by throughput/token-accounting checks"}
if a.output:
 with a.output.open("x") as f:f.write(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
if not result["all_passed"]:raise SystemExit(2)
