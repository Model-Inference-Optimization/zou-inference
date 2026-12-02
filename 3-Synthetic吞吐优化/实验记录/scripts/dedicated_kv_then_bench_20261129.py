from pathlib import Path
import sys,time,json,urllib.request,subprocess,datetime
R=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127');name='zeroq-packed-002';out=R/'results'/name
launch=json.loads((out/'launch.json').read_text())
def rpc():
 q=urllib.request.Request('http://127.0.0.1:18011/collective_rpc',data=json.dumps({'method':'task3_execution_pipeline_status','args':[],'kwargs':{}}).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(q,timeout=30) as f:return json.load(f)
def idle():
 with urllib.request.urlopen('http://127.0.0.1:18011/metrics',timeout=15) as f:s=f.read().decode()
 a=[float(l.split()[-1]) for l in s.splitlines() if l.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
 assert len(a)==8 and not any(a),a
 return s
end=time.monotonic()+1500
while time.monotonic()<end:
 if not Path('/proc',str(launch['pid'])).exists():raise RuntimeError('launch root exited')
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=3) as f:assert f.status==200
  break
 except Exception:time.sleep(10)
else:raise RuntimeError('startup deadline reached; service left unchanged')
log=(out/'service.log').read_text()
assert log.count('[c64-dedicated-kv] ')==4,log.count('[c64-dedicated-kv] ')
(out/'diagnostic-metrics-before.txt').write_text(idle())
(out/'status-before.json').write_text(json.dumps(rpc()))
print(json.dumps({'phase':'healthy','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'workers':4}),flush=True)
smoke=subprocess.run([sys.executable,'-B',str(R/'scripts/mixed_correctness_gate_20261129.py'),name],cwd=R)
assert smoke.returncode==0,'mixed/graph transition smoke failed'
status=rpc();(out/'activation.json').write_text(json.dumps(status));assert status['results'][0]['zeroq']['counters']['packed_calls']>0,'ZeroQ did not activate'
ret=subprocess.run([sys.executable,'-B',str(R/'scripts/bench_c64.py'),name,'synthetic-c64-01'],cwd=R)
(out/'status-after.json').write_text(json.dumps(rpc()))
assert ret.returncode==0,'bench controller failed'
ret=subprocess.run([sys.executable,'-B',str(R/'scripts/audit_c64.py'),name,'synthetic-c64-01'],cwd=R)
assert ret.returncode==0,'accounting failed'
print(json.dumps({'phase':'done','utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}),flush=True)
