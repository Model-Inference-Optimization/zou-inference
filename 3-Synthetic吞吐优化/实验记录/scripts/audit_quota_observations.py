"""Audit joint release observations within the retained benchmark log range."""
from pathlib import Path
from collections import Counter,defaultdict
import json,sys,statistics,hashlib
R=Path("/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127")
service,name=sys.argv[1:3]
d=R/"results"/service;rd=d/name
a=json.loads((rd/"service-log-offset-before.json").read_text())["offset"]
b=json.loads((rd/"service-log-offset-after.json").read_text())["offset"]
raw=(d/"service.log").read_bytes()[a:b]
rows=[]
for line in raw.decode(errors="replace").splitlines():
 marker="[syn-c64-quota] "
 if marker in line:
  rows.append(json.loads(line.split(marker,1)[1]))
joint=defaultdict(dict);duplicates=0
for row in rows:
 if row.get("observed_release"):
  key=(row["wave"],row["step"]);rank=row["rank"]
  duplicates+=int(rank in joint[key]);joint[key][rank]=row
complete={k:v for k,v in joint.items() if set(v)=={0,1,2,3}}
reasons=Counter();ready=Counter();eligible=[];changed=[];mismatch=[]
for key,rs in complete.items():
 signatures={json.dumps({k:r[k] for k in ("states","ready","reason","eligible","demand_mask")},sort_keys=True) for r in rs.values()}
 if len(signatures)!=1:mismatch.append(key);continue
 x=rs[0];reasons[x["reason"]]+=1;ready[str(tuple(x["ready"]))]+=1
 if x["eligible"]:eligible.append(key)
 if any(r["changed"] for r in rs.values()):changed.append(key)
spare=sum(sum(complete[k][r]["ready"])-4*min(complete[k][r]["ready"]) for k in eligible for r in [0])
cpu=[r["schedule_cpu_us"] for r in rows]
result=dict(service=service,round=name,scope="whole official job incl warmup and drain; not isolated formal phase",
 log_range=[a,b],log_range_sha256=hashlib.sha256(raw).hexdigest(),rows=len(rows),
 observed_release_epochs=len(joint),complete_four_rank_epochs=len(complete),duplicate_rank_epoch_rows=duplicates,
 mismatched_joint_states=mismatch,release_reasons=dict(reasons),ready_vectors=dict(ready),
 eligible_joint_epochs=len(eligible),eligible_fraction=len(eligible)/len(complete) if complete else 0,
 changed_joint_epochs=len(changed),potential_additional_admissions_at_eligible_releases=spare,
 actual_new_prefill_admissions=sum(r["new_prefills"] for r in rows),
 actual_prefill_rows=sum(r["scheduled_prefill_rows"] for r in rows),
 CPU_schedule_us_sum=sum(cpu),CPU_schedule_us_median=statistics.median(cpu) if cpu else None,
 dropped_events=max((r["dropped_events"] for r in rows),default=0),
 instrumentation_only=True)
assert not duplicates and not mismatch and result["dropped_events"]==0
out=rd/"quota-observation-audit.json"
with out.open("x") as f:json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
