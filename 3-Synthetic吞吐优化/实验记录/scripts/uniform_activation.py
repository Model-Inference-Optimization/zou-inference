from pathlib import Path
import json,time,urllib.request,urllib.error,concurrent.futures,threading,hashlib,datetime
B=Path("/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127")
O=B/"results/uniform-k4-canary-001/diagnostic-activation-01"
O.mkdir()
def req(path,body=None,headers=None,timeout=180):
 r=urllib.request.Request("http://127.0.0.1:18011"+path,data=None if body is None else json.dumps(body).encode(),headers={"Content-Type":"application/json",**(headers or {})})
 with urllib.request.urlopen(r,timeout=timeout) as f:return json.load(f)
def idle():
 with urllib.request.urlopen("http://127.0.0.1:18011/metrics",timeout=10) as f:s=f.read().decode()
 vals=[float(x.split()[-1]) for x in s.splitlines() if x.startswith(("vllm:num_requests_running{","vllm:num_requests_waiting{"))]
 assert len(vals)==8 and not any(vals),vals
 return s
(O/"metrics-before.txt").write_text(idle())
(O/"status-before.json").write_text(json.dumps(req("/collective_rpc",{"method":"task3_uniform_k4_status","args":[],"kwargs":{}})))
bar=threading.Barrier(64)
def one(i):
 prompt="Diagnostic "+str(i)+". Write a Python implementation with detailed comments and tests.\n"+"def value(x): return (x * 17 + 11) % 1009\n"*120
 body={"model":"deepseek-v4-flash","prompt":prompt,"max_tokens":512,"temperature":0,"seed":42,"ignore_eos":True,"return_token_ids":True,"cache_salt":"uniform-activation-01-"+str(i)}
 bar.wait();t=time.monotonic()
 try:
  data=req("/v1/completions",body,{"X-data-parallel-rank":str(i%4)})
  result={"index":i,"rank":i%4,"elapsed":time.monotonic()-t,"response":data}
  (O/(str(i)+".json")).write_text(json.dumps(result));return {"i":i,"elapsed":result["elapsed"],"out":data["usage"]["completion_tokens"]}
 except Exception as e:
  msg={"index":i,"error":type(e).__name__,"message":str(e)}
  if isinstance(e,urllib.error.HTTPError):msg["body"]=e.read().decode()[:2000]
  (O/(str(i)+".json")).write_text(json.dumps(msg));return msg
with concurrent.futures.ThreadPoolExecutor(64) as pool:
 results=list(pool.map(one,range(64)))
print(json.dumps({"responses":len(results),"errors":[r for r in results if "error" in r],"elapsed_max":max([r.get("elapsed",0) for r in results])}),flush=True)
time.sleep(2)
(O/"metrics-after.txt").write_text(idle())
(O/"status-after.json").write_text(json.dumps(req("/collective_rpc",{"method":"task3_uniform_k4_status","args":[],"kwargs":{}})))
(O/"summary.json").write_text(json.dumps(results))
print((O/"status-after.json").read_text(),flush=True)
