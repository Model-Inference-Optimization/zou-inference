from pathlib import Path
import json,time,subprocess,urllib.request
R=Path(__file__).resolve().parents[1];ID='sglang-tp4-k4-003';O=R/'results'/ID;SG=R/'runtime/sglang-884b0b9e'
pid=json.loads((O/'launch.json').read_text())['pid'];end=time.monotonic()+1200
while time.monotonic()<end:
 assert Path('/proc',str(pid)).exists(),'OwnedSGLangprocess exited'
 try:
  with urllib.request.urlopen('http://127.0.0.1:18011/health',timeout=3) as f:assert f.status==200
  break
 except OSError:time.sleep(5)
else:raise RuntimeError('SGLangreadinessdeadline')
print('SGLangready; nativecanary',flush=True)
q=subprocess.run([str(SG/'venv/bin/python'),'-B',str(SG/'scripts/native_canary.py'),'--output',str(O/'canary-001')],cwd=R)
assert q.returncode==0,'NativeSGLangcanaryfailed'
print('SGLangcanarypassed; officialsamebenchscreen',flush=True)
q=subprocess.run(['python3','-B',str(R/'scripts/bench_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert q.returncode==0
q=subprocess.run(['python3','-B',str(R/'scripts/audit_c64.py'),ID,'synthetic-c64-01'],cwd=R);assert q.returncode==0
