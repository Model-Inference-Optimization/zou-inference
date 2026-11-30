from pathlib import Path
import argparse, os, subprocess, json, time, urllib.request, signal, hashlib, sys, importlib.util
P=Path("/home/zoujiarui/aiinfra/task7")
W=P/"work/prose-c64-20261130"
BASE=P/"results/prose-c64-20261130"
KEY=(P/"runtime/bench-model-key").read_text().strip()
HEADERS={"Authorization":"Bearer "+KEY}

def get(route):
 with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18007"+route,headers=HEADERS),timeout=10) as r:return r.read()

def snapshot(r,name):
 (r/name).write_bytes(get("/metrics"))

def stop(pid):
 proc=Path("/proc",str(pid))
 if not proc.exists():return
 cmd=(proc/"cmdline").read_bytes()
 if b"vllm" not in cmd or b"18007" not in cmd:raise RuntimeError("Unexpected service identity")
 os.kill(pid,signal.SIGTERM)
 for _ in range(90):
  if not proc.exists():break
  try:
   if (proc/"stat").read_text().split()[2]=="Z":break
  except FileNotFoundError:break
  time.sleep(1)
 else:raise RuntimeError("Own service did not terminate cleanly")
 for _ in range(60):
  values=subprocess.check_output(["nvidia-smi","-i","4,5,6,7","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True)
  if all(int(v)<1000 for v in values.splitlines()):return
  time.sleep(1)
 raise RuntimeError("GPU4-7 did not become free; not killing unknown processes")

def official(r):
 spec=importlib.util.spec_from_file_location("b",P/"scripts/bench_remote.py")
 b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
 token,base,url=b.load_settings(None)
 profile=next(x for x in b.get_json(base+"/v1/profiles",token)["profiles"] if x["id"]=="prose-v1")
 assert profile["sha256"]=="6f0866116544c8504fb9d3ade43a29854172a2a21af660d24b0c70212b363af0"
 snapshot(r,"metrics-before.txt")
 rc=subprocess.call([sys.executable,str(P/"scripts/bench_remote.py"),"--profiles","prose-v1","--concurrency","64","--seed","42","--out",str(r/"official")],cwd=P)
 snapshot(r,"metrics-after.txt")
 (r/"bench-exit.json").write_text(json.dumps({"returncode":rc,"finished":time.time()}))
 if rc:raise RuntimeError("formal bench failed; artifacts retained")
 d=json.loads((r/"official/prose-v1/result.json").read_text());pt=d["points"][0]
 print(json.dumps({"run":r.name,"valid":d["valid"],"agg":pt["agg"],"requests_ok":pt["requests_ok"],"requests_err":pt["requests_err"]}),flush=True)
 assert d["benchmark"]["runner_sha256"]=="6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392"
 assert d["benchmark"]["assets_sha256"]["prose/suite.jsonl"]=="51a9a7fbc18ce21a79ac0bf197ca5a268ef7811f354fbb3979355ade28b33f6c"

def golden(r):
 reference=json.loads((BASE/"baseline-r1/golden.json").read_text())
 samples=[]
 for x in reference:
  req=urllib.request.Request("http://127.0.0.1:18007/v1/chat/completions",data=json.dumps(x["request"]).encode(),headers={**HEADERS,"Content-Type":"application/json"})
  with urllib.request.urlopen(req,timeout=120) as resp: actual=json.load(resp)
  samples.append({"request":x["request"],"response":actual,"exact_content":actual["choices"][0]["message"].get("content")==x["response"]["choices"][0]["message"].get("content")})
 (r/"golden.json").write_text(json.dumps(samples,ensure_ascii=False,indent=2))
 print("golden exact content",sum(x["exact_content"] for x in samples),"/",len(samples),flush=True)

def start(name,extra,env_extra=None):
 r=BASE/name;r.mkdir(exist_ok=False)
 args=["bash",str(W/"start.sh"),"--enable-force-include-usage","--enable-prompt-tokens-details",*extra]
 (r/"start.sh").write_text((W/"start.sh").read_text())
 (r/"launch.json").write_text(json.dumps({"args":args,"env":env_extra or {}},indent=2))
 env=os.environ.copy()
 for k in list(env):
  if k.startswith(("VLLM_","NCCL_","DG_","B12X_","FLASHINFER_")) or k=="PYTHONPATH":env.pop(k)
 env.update(env_extra or {})
 f=subprocess.Popen(args,cwd=P,env=env,stdout=(r/"service.log").open("ab",buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
 (r/"service.pid").write_text(str(f.pid))
 for _ in range(180):
  if f.poll() is not None:raise RuntimeError("candidate startup exited; inspect retained log")
  try:
   get("/health");break
  except Exception:time.sleep(5)
 else:raise RuntimeError("candidate startup timeout; own service retained")
 print(name,"ready",f.pid,flush=True)
 golden(r)
 official(r)
 return f.pid

