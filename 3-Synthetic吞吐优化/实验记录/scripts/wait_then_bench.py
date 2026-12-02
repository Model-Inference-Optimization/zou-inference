from pathlib import Path
import json,time,urllib.request,urllib.error,subprocess,sys
root=Path("/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127")
service=sys.argv[1]
pid=json.loads((root/"results"/service/"launch.json").read_text())["pid"]
deadline=time.monotonic()+1800
while time.monotonic()<deadline:
    if not (Path("/proc")/str(pid)).exists():raise SystemExit("Owned service exited before readiness")
    try:
        with urllib.request.urlopen("http://127.0.0.1:18011/health",timeout=5) as response:
            if response.status==200:break
    except (OSError,urllib.error.URLError):pass
    time.sleep(15)
else:raise SystemExit("Readiness deadline reached; service/log preserved")
print("service ready; starting official C64",flush=True)
raise SystemExit(subprocess.run(["python3","-B",str(root/"scripts/bench_c64.py"),service,"synthetic-c64-01"]).returncode)
