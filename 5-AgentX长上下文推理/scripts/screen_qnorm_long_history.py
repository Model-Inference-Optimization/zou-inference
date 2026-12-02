"""Real-text mixed-history stress screening. This is NOT organization benchmark."""
import concurrent.futures,datetime,hashlib,importlib.util,json,os,pathlib,subprocess,sys,threading,time,urllib.request,uuid
ROOT=pathlib.Path("/home/zoujiarui/aiinfra/task4")
NOTE=("A distributed database receives a transaction and parses its statements. The planner selects indexes and the workers read records. A write ahead log makes committed changes durable. The scheduler balances short interactive requests with larger analytical jobs. Measuring waiting time separately from execution identifies queueing, memory traffic, computation, and communication costs. Locks protect updates while recovery restores consistency. These archived notes describe design decisions. ")
def http(path,body=None,rank=None,timeout=1800):
 h={"Content-Type":"application/json"}
 if rank is not None:h["X-data-parallel-rank"]=str(rank)
 q=urllib.request.Request("http://127.0.0.1:8001"+path,data=json.dumps(body).encode() if body is not None else None,headers=h)
 with urllib.request.urlopen(q,timeout=timeout) as s:return json.loads(s.read())
def main(run):
 parent=ROOT/"results"/run;qual=json.loads((parent/"qnorm-qualification.json").read_text());assert qual["passed"]
 nonce=uuid.uuid4().hex;out=parent/("long-history-screen-"+nonce);out.mkdir();generation=json.loads((parent/"effective-config.json").read_text())["environment"]["TASK4_LAUNCH_GENERATION"]
 manifest=dict(run=run,generation=generation,nonce=nonce,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),classification="screening, not official AgentX",concurrency=64,rounds=3,targets=[192000]*32+[64000]*16+[4096]*16,outputs=128,forced_rank="lane modulo 4",workload="real prose, each lane independently salted; followups extend complete history by 1024 tokens",formal_performance_claim=None)
 (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n");print(json.dumps(dict(output=str(out),manifest=manifest)),flush=True)
 seed_prompt=NOTE*64;tok=http("/tokenize",dict(model="deepseek-v4-flash",messages=[dict(role="user",content=seed_prompt)],chat_template_kwargs=dict(thinking=False)))["count"];ratio=tok/64
 lane_prompts={};counts={}
 for target in set(manifest["targets"]):
  repeats=max(1,int((target-100)/ratio));text=NOTE*repeats
  count=http("/tokenize",dict(model="deepseek-v4-flash",messages=[dict(role="user",content=text)],chat_template_kwargs=dict(thinking=False)))["count"]
  lane_prompts[target]=text;counts[target]=count
 (out/"actual-input-calibration.json").write_text(json.dumps(counts,indent=2)+"\n")
 stop=threading.Event();samples=[];lock=threading.Lock();requests=[]
 env=json.loads((ROOT/"results/continuation-20261121-resource-envelope/resource-envelope.json").read_text());cg=pathlib.Path("/sys/fs/cgroup")/env["aggregate_slice"].lstrip("/")
 def sampler():
  while not stop.is_set():
   row=dict(time=time.time())
   for name in ["memory.current","memory.peak","memory.events","cpu.stat"]:
    try:row[name]=(cg/name).read_text().strip()
    except OSError:pass
   try:row["gpu"]=subprocess.check_output(["nvidia-smi","-i","4,5,6,7","--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader"],text=True,timeout=8).strip()
   except Exception as exc:row["gpu_error"]=type(exc).__name__
   with (out/"resources.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
   stop.wait(5)
 def request(lane,round_):
  target=manifest["targets"][lane];text="Archive for session "+str(lane)+". "+lane_prompts[target]
  if round_:text+=("\nLater design update: "+NOTE*max(1,int(1024/ratio)))*round_
  text+="\nSummarize the database design tradeoffs as a coherent paragraph."
  body=dict(model="deepseek-v4-flash",messages=[dict(role="user",content=text)],temperature=0,max_tokens=128,ignore_eos=True,stream=False,chat_template_kwargs=dict(thinking=False),cache_salt="task4-qnorm-screen-"+nonce+"-"+str(lane))
  started=time.time();record=dict(lane=lane,rank=lane%4,round=round_,target=target,start=started,prompt_sha256=hashlib.sha256(text.encode()).hexdigest())
  try:
   response=http("/v1/chat/completions",body,lane%4);choice=response["choices"][0];content=choice["message"].get("content") or "";usage=response.get("usage",{})
   record.update(success=bool(content.strip()) and usage.get("completion_tokens")==128,usage=usage,finish_reason=choice.get("finish_reason"),content=content)
  except Exception as exc:record.update(success=False,error=repr(exc))
  record["end"]=time.time();record["seconds"]=record["end"]-started
  with lock:
   requests.append(record)
   with (out/"requests.jsonl").open("a") as f:f.write(json.dumps(record)+"\n")
  print(json.dumps({k:v for k,v in record.items() if k not in ("content","usage")}),flush=True);return record
 worker=threading.Thread(target=sampler,daemon=True);worker.start()
 try:
  for round_ in range(3):
   with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:rows=list(pool.map(lambda lane:request(lane,round_),range(64)))
   if not all(x["success"] for x in rows):break
 finally:stop.set();worker.join(timeout=10)
 spec=importlib.util.spec_from_file_location("screen_verify",ROOT/"scripts/verify_workload_candidate_spawn_20261121.py");v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
 cfg=json.loads((parent/"effective-config.json").read_text());launch=json.loads((parent/"launch.json").read_text());context=dict(root=ROOT,out=parent,config=cfg,launch=launch,generation=generation,snapshot_dir=parent/"workload-snapshots"/generation,template_name=v.COMBINATION_TEMPLATE)
 snapshots=v.snapshots(context);idle=v.validate_clear(snapshots)
 qstate=http("/collective_rpc",dict(method="task4_qnorm_inplace_status",timeout=30))
 logs=(parent/"service.log").read_text(errors="replace");ooms=sum("out of memory" in line.lower() for line in logs.splitlines())
 summary=dict(passed=len(requests)==192 and all(x["success"] for x in requests) and idle and ooms==0,requests=len(requests),failures=sum(not x["success"] for x in requests),scheduler_idle=idle,oom_log_lines=ooms,qnorm=qstate,actual_input_counts=counts,manifest=str(out/"manifest.json"),formal_performance_claim=None)
 (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n");(parent/"latest-long-history-screen.json").write_text(json.dumps(dict(output=str(out),**summary),indent=2)+"\n");print(json.dumps(summary),flush=True)
 return 0 if summary["passed"] else 1
if __name__=="__main__":raise SystemExit(main(sys.argv[1]))
