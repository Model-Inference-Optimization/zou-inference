from pathlib import Path
import json, os, socket, subprocess, sys, datetime
root=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
config=json.loads((root/"configs"/((sys.argv[1] if len(sys.argv)>1 else "baseline-002")+".json")).read_text())
for port in (18011,29611,29612):
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1",port))==0: raise RuntimeError("Experiment port occupied")
pids=subprocess.check_output(["nvidia-smi","-i","0,1,2,3","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
if pids: raise RuntimeError("Authorized GPU set occupied")
env={k:v for k,v in os.environ.items() if not k.startswith(("TASK3_","TASK4_","VLLM_","NCCL_")) and not any(s in k.upper() for s in ("API_KEY","API_TOKEN","AUTH_TOKEN","AUTHORIZATION","SECRET"))}
env.update(config["environment"])
log=Path(config["log"])
if log.exists(): raise RuntimeError("Launch evidence already exists")
with log.open("xb",buffering=0) as output:
    command=["taskset","-c","0-95",*config["argv"]]
    child=subprocess.Popen(command,cwd=config["cwd"],env=env,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
record={"pid":child.pid,"run":config["id"],"gpu_ids":[0,1,2,3],"model_port":18011,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"config":str(root/"configs"/((sys.argv[1] if len(sys.argv)>1 else "baseline-002")+".json")),"log":str(log)}
(log.parent/"launch.json").write_text(json.dumps(record,indent=2))
print(json.dumps(record),flush=True)
