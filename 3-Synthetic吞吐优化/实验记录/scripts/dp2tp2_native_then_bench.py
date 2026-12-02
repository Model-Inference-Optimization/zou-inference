from pathlib import Path
import json,time,subprocess,hashlib,sys
r=Path("/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127")
service="dp2tp2-k4-native-001"
d=r/"results"/service
pid=json.loads((d/"launch.json").read_text())["pid"]
deadline=time.monotonic()+1800
while time.monotonic()<deadline:
 p=d/"canary-local-v2-01/summary.json"
 if p.exists():
  proof=json.loads(p.read_text());assert proof["GPU_smoke_passed"] and proof["requests"]==73;break
 if not Path("/proc",str(pid)).exists():raise RuntimeError("Owned service exited")
 time.sleep(10)
else:raise RuntimeError("No canary qualification; no official job submitted")
rd=d/"synthetic-c64-01";rd.mkdir(exist_ok=True)
with (rd/"service-log-offset-before.json").open("x") as f:json.dump({"offset":(d/"service.log").stat().st_size,"scope":"whole official job incl warmup and drain; no phase timestamp attribution"},f)
subprocess.run(["python3","-u","-B",str(r/"scripts/bench_c64.py"),service,"synthetic-c64-01"],check=True)
with (rd/"service-log-offset-after.json").open("x") as f:json.dump({"offset":(d/"service.log").stat().st_size},f)
subprocess.run(["python3","-B",str(r/"scripts/audit_c64.py"),service,"synthetic-c64-01"],check=True)
print("QUALIFIED NATIVE DP2TP2 FINISHED",flush=True)
