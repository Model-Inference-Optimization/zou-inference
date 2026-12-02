from pathlib import Path
import json,time,urllib.request,urllib.error,concurrent.futures,hashlib,datetime
B=Path("/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127")
O=B/"results/k3-context-canary-001/canary-local-01";O.mkdir()
def call(path,body=None,timeout=180,headers=None):
 req=urllib.request.Request("http://127.0.0.1:18011"+path,data=json.dumps(body).encode() if body is not None else None,headers={"Content-Type":"application/json",**(headers or {})})
 with urllib.request.urlopen(req,timeout=timeout) as f:
  raw=f.read()
  return json.loads(raw) if raw else {}
deadline=time.monotonic()+1200
while time.monotonic()<deadline:
 try:call("/health",timeout=3);break
 except OSError:time.sleep(10)
else:raise RuntimeError("K3 service not ready")
def idle():
 with urllib.request.urlopen("http://127.0.0.1:18011/metrics",timeout=10) as f:s=f.read().decode()
 vals=[float(x.split()[-1]) for x in s.splitlines() if x.startswith(("vllm:num_requests_running{","vllm:num_requests_waiting{"))]
 assert len(vals)==8 and not any(vals),vals
 return s
(O/"metrics-before.txt").write_text(idle())
for method in ["syn_k3_context_status","task3_nonadaptive_varlen_status","task3_execution_pipeline_status"]:
 (O/(method+"-before.json")).write_text(json.dumps(call("/collective_rpc",{"method":method,"args":[],"kwargs":{}})))
count=0
for case,n in [("short",1),("heterogeneous",8),("c64",64)]:
 d=O/case;d.mkdir()
 def one(i):
  reps=1 if case=="short" else [1,32,150,220][i%4] if case=="heterogeneous" else 210
  prompt="Write Python code with tests for problem "+str(i)+".\n"+"Each item contains an integer value and a linked sequence of dependent keys. "*reps
  body={"model":"deepseek-v4-flash","prompt":prompt,"max_tokens":128 if n<64 else 512,"temperature":0,"seed":42,"ignore_eos":True,"return_token_ids":True,"cache_salt":"k3canary-"+case+"-"+str(i),"logprobs":1 if n==1 else None}
  try:
   start=time.monotonic();x=call("/v1/completions",body,headers={"X-data-parallel-rank":str(i%4)})
   choice=x["choices"][0];ids=choice["token_ids"]
   assert len(ids)==body["max_tokens"] and x["usage"]["completion_tokens"]==len(ids)
   assert all(type(t) is int and t>=0 for t in ids)
   row={"index":i,"elapsed":time.monotonic()-start,"response":x}
  except Exception as e:
   row={"index":i,"error":type(e).__name__,"message":str(e)}
   if isinstance(e,urllib.error.HTTPError):row["body"]=e.read().decode()[:3000]
  (d/(str(i)+".json")).write_text(json.dumps(row));return row
 start=time.monotonic()
 with concurrent.futures.ThreadPoolExecutor(n) as pool:rs=list(pool.map(one,range(n)))
 time.sleep(1);(d/"metrics-after.txt").write_text(idle())
 errors=[x for x in rs if "error" in x]
 print(json.dumps({"case":case,"requests":n,"elapsed":time.monotonic()-start,"errors":errors}),flush=True)
 assert not errors
 count+=n
for method in ["syn_k3_context_status","task3_nonadaptive_varlen_status","task3_execution_pipeline_status"]:
 (O/(method+"-after.json")).write_text(json.dumps(call("/collective_rpc",{"method":method,"args":[],"kwargs":{}})))
s=(B/"results/k3-context-canary-001/service.log").read_text(errors="replace")
assert s.count("[syn-k3-context-profile]")==4
assert not any("Traceback" in x or ") ERROR " in x for x in s.splitlines())
summary={"GPU_smoke_passed":True,"requests":count,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"formal_benchmark":False,"full_model_quality_established":False,"scope":"Original K3 numerical math, q4 shape/profile compatibility and mixed/variable batch smoke; not a new full quality gate"}
(O/"summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
