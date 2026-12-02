from pathlib import Path
import json,urllib.request,time,traceback
R=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
pid=json.loads((R/'results/context-gate-002/launch.json').read_text())['pid']
end=time.monotonic()+1500
while time.monotonic()<end:
 assert Path('/proc',str(pid)).exists()
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=3) as f:assert f.status==200
  break
 except OSError:time.sleep(10)
else:raise RuntimeError('readinessdeadline')
with urllib.request.urlopen('http://127.0.0.1:18011/metrics',timeout=10) as f:s=f.read().decode()
a=[float(l.split()[-1]) for l in s.splitlines() if l.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))];assert len(a)==8 and not any(a)
req=urllib.request.Request('http://127.0.0.1:18011/collective_rpc',data=json.dumps({'method':'context_projection_gate','args':[],'kwargs':{'generations':2}}).encode(),headers={'Content-Type':'application/json'})
try:
 with urllib.request.urlopen(req,timeout=600) as f:x=json.load(f)
 (R/'records/context-projection-gate-002-rpc.json').write_text(json.dumps(x,indent=2));print('RPC complete',flush=True)
except BaseException:
 (R/'records/context-projection-gate-002-rpc-error.txt').write_text(traceback.format_exc());raise
