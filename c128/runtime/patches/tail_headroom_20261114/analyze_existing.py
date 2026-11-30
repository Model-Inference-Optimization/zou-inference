"""Read-only existing-result audit. Output only inside this candidate directory."""
from pathlib import Path
import collections
import gzip
import hashlib
import json
import re
import statistics
ROOT=Path(__file__).resolve().parent
TASK=Path("/home/zoujiarui/aiinfra/task3")
RUNS={"best":"20261113T165748Z-7932ed60","phase":"20261113T203510Z-ff29885a"}
TAGS={"best":"20261113T171418","phase":"20261113T204751"}
def metric_values(path):
    result={}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            key,value=line.rsplit(" ",1)
            try:result[key]=float(value)
            except ValueError:pass
    return result
out={}
for label,run in RUNS.items():
    d=TASK/"results"/run
    records=json.loads((d/"formal-records.json").read_text())
    summary=json.loads((d/"summary.json").read_text())
    first_last=max(r["first_token_offset_s"] for r in records)
    finish_last=max(r["finished_offset_s"] for r in records)
    before=metric_values(d/"formal-metrics-before.txt")
    after=metric_values(d/"formal-metrics-after.txt")
    metrics=collections.defaultdict(float)
    names={"vllm:spec_decode_num_drafts_total","vllm:spec_decode_num_draft_tokens_total",
      "vllm:spec_decode_num_accepted_tokens_total","vllm:iteration_tokens_total_count",
      "vllm:request_queue_time_seconds_sum","vllm:request_prefill_time_seconds_sum",
      "vllm:request_decode_time_seconds_sum"}
    for key,value in after.items():
        name=key.split("{")[0]
        if name in names:metrics[name]+=value-before.get(key,0)
    second=sorted((r for r in records if r["request_ordinal"]==1),key=lambda r:r["first_token_offset_s"])
    groups=[]
    for record in second:
        if not groups or record["first_token_offset_s"]-groups[-1][0]["first_token_offset_s"]>.05:
            groups.append([])
        groups[-1].append(record)
    traces=[]
    for p in sorted((TASK/"results/profiles").glob(TAGS[label]+"*json.gz")):
        events=json.loads(gzip.decompress(p.read_bytes()))["traceEvents"]
        anns=[e for e in events if e.get("cat")=="user_annotation" and e.get("name","").startswith("execute_context")]
        starts=[e["ts"] for e in anns]
        gaps=[(b-a)/1000 for a,b in zip(starts,starts[1:])]
        kernels=[e for e in events if e.get("cat")=="kernel"]
        traces.append({"source":str(p),"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
          "annotation_counts":dict(collections.Counter(e["name"] for e in anns)),
          "steady_last_five_step_gap_ms":gaps[-5:],
          "graph_kernel_counts":dict(collections.Counter(str(e.get("args",{}).get("graph id")) for e in kernels))})
    out[label]={"run":run,"summary":summary,"formal_records_sha256":hashlib.sha256((d/"formal-records.json").read_bytes()).hexdigest(),
       "last_first_token_s":first_last,"last_finish_s":finish_last,
       "pure_decode_tail_s":finish_last-first_last,"formal_metrics_delta":dict(metrics),
       "second_round_first_token_groups_50ms":{"count":len(groups),
         "rank_diversity_histogram":dict(collections.Counter(len(set(x["dp_rank"] for x in g)) for g in groups)),
         "caveat":"Client timing clusters, NOT exact scheduler or GPU batch counts."},
       "decode_traces":traces,
       "steady_step_gap_median_ms":statistics.median(v for t in traces for v in t["steady_last_five_step_gap_ms"])}
out["comparison"]={
 "endpoint_delta_s":out["phase"]["last_finish_s"]-out["best"]["last_finish_s"],
 "pure_tail_delta_s":out["phase"]["pure_decode_tail_s"]-out["best"]["pure_decode_tail_s"],
 "steady_step_gap_ratio":out["phase"]["steady_step_gap_median_ms"]/out["best"]["steady_step_gap_median_ms"],
 "tail_cause":"Length-bound query clipping is source-proven and CPU-reproduced; prevalence needs a live tail trace.",
 "GPU_or_HTTP_actions":False}
(ROOT/"existing-evidence.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps({k:{x:y for x,y in v.items() if x in ("last_first_token_s","last_finish_s","pure_decode_tail_s","steady_step_gap_median_ms","formal_metrics_delta")} for k,v in out.items() if k!="comparison"},indent=2))
print(json.dumps(out["comparison"],indent=2))
