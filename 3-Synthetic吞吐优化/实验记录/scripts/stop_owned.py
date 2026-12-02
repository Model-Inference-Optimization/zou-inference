"""Stop only an idle service belonging to this experiment and physical GPUs 0-3."""
from pathlib import Path
import sys,json,os,signal,subprocess,time,datetime,urllib.request
ROOT=Path("/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127")
service=sys.argv[1];d=ROOT/"results"/service
rounds=list(d.glob("synthetic-c64-*"));assert rounds
for rd in rounds:
 assert json.loads((rd/"terminal-status.json").read_text())["status"]=="completed"
 assert len(json.loads((rd/"artifact-manifest.json").read_text()))==8
with urllib.request.urlopen("http://127.0.0.1:18011/metrics",timeout=10) as f:m=f.read().decode()
idle=[x for x in m.splitlines() if x.startswith(("vllm:num_requests_running{","vllm:num_requests_waiting{"))]
assert len(idle)==8 and all(float(x.split()[-1])==0 for x in idle),idle
pid=json.loads((d/"launch.json").read_text())["pid"]
cmd=(Path("/proc")/str(pid)/"cmdline").read_bytes().split(b"\0")
assert b"--port" in cmd and b"18011" in cmd and os.getpgid(pid)==pid
workers=subprocess.check_output(["nvidia-smi","-i","0,1,2,3","--query-compute-apps=pid","--format=csv,noheader"],text=True).split()
assert len(workers)==4 and all(os.getpgid(int(p))==pid for p in workers)
record=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),service=service,pid=pid,workers=workers,idle_metrics=idle,signal="SIGTERM")
p=ROOT/"records"/(service+"-stop-"+str(time.time_ns())+".json")
with p.open("x") as f:json.dump(record,f,indent=2)
os.killpg(pid,signal.SIGTERM)
for i in range(30):
 remaining=subprocess.check_output(["nvidia-smi","-i","0,1,2,3","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
 if not remaining:break
 time.sleep(1)
else:raise RuntimeError("GPU set not released; no launch permitted")
print(json.dumps(dict(stopped=service,pid=pid,authorized_gpu_set_free=True,record=str(p))))
