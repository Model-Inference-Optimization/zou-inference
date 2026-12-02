from pathlib import Path
import subprocess,json,sys,time
r=Path("/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127")
service=sys.argv[1]
for n in sys.argv[2:]:
    print("starting",service,n,flush=True)
    p=subprocess.run(["python3","-B",str(r/"scripts/bench_c64.py"),service,n])
    if p.returncode:raise SystemExit(p.returncode)
    result=json.loads((r/"results"/service/n/"result.json").read_text())
    x=result["points"][0]
    print(json.dumps({"round":n,"window":x["agg"]["output_tps_window"],"complete":x["agg"]["output_tps"],"ok":x["requests_ok"],"err":x["requests_err"]}),flush=True)
    if x["requests_err"]:raise SystemExit("Failed round preserved; no automatic next round")
    time.sleep(10)
