from pathlib import Path
import json,time,urllib.request,subprocess
R=Path(__file__).resolve().parents[1];ID="uniform-k4-tensor-gate-001";O=R/"results"/ID
pid=json.loads((O/"launch.json").read_text())["pid"];end=time.monotonic()+1200
while time.monotonic()<end:
 assert Path("/proc",str(pid)).exists(),"Owned process exited"
 s=(O/"service.log").read_text(errors="replace")
 if "Engine core initialization failed" in s:raise RuntimeError("startup failed")
 try:
  with urllib.request.urlopen("http://127.0.0.1:18011/health",timeout=3) as f:assert f.status==200
  break
 except OSError:time.sleep(5)
else:raise RuntimeError("Readiness deadline")
def rpc(method,args):
 req=urllib.request.Request("http://127.0.0.1:18011/collective_rpc",data=json.dumps({"method":method,"args":args,"kwargs":{}}).encode(),headers={"Content-Type":"application/json"})
 with urllib.request.urlopen(req,timeout=60) as f:return json.load(f)
print("Tensor gate service ready; arm all ranks",flush=True)
(O/"tensor-gate-armed.json").write_text(json.dumps(rpc("syn_uniform_tensor_gate_arm",["short-greedy-001"])))
p=subprocess.run(["python3","-B",str(R/"scripts/uniform_tensor_gate_requests_001.py")],cwd=R);assert p.returncode==0,"diagnostic request failure"
status=rpc("syn_uniform_tensor_gate_status",[])
(O/"tensor-gate-status.json").write_text(json.dumps(status,indent=2))
print(json.dumps(status),flush=True)
