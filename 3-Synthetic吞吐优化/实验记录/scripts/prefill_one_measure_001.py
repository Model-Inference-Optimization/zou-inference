from pathlib import Path
import json,time,subprocess,urllib.request
R=Path(__file__).resolve().parents[1];ID="prefill-one-001";O=R/"results"/ID
pid=json.loads((O/"launch.json").read_text())["pid"];end=time.monotonic()+1500
while time.monotonic()<end:
 assert Path("/proc",str(pid)).exists(),"Owned process exited"
 s=(O/"service.log").read_text(errors="replace")
 if "Engine core initialization failed" in s:raise RuntimeError("startup failed")
 try:
  with urllib.request.urlopen("http://127.0.0.1:18011/health",timeout=3) as f:assert f.status==200
  break
 except OSError:time.sleep(5)
else:raise RuntimeError("Readiness deadline")
assert s.count("[prefill-batch-capacity] ")==4,"Four B1 installs required"
print("One-prefill service ready;74 requests including C64 actual4100/1024,zero cache canary",flush=True)
p=subprocess.run(["python3","-B",str(R/"scripts/short_context_canary_001.py"),ID],cwd=R);assert p.returncode==0,"canary failed"
print("Canary passed; original official benchmark service next",flush=True)
p=subprocess.run(["python3","-B",str(R/"scripts/bench_c64.py"),ID,"synthetic-c64-01"],cwd=R);assert p.returncode==0
p=subprocess.run(["python3","-B",str(R/"scripts/audit_c64.py"),ID,"synthetic-c64-01"],cwd=R);assert p.returncode==0
