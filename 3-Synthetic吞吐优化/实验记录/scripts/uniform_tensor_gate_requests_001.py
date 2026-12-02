from pathlib import Path
import json,time,urllib.request,urllib.error,concurrent.futures,threading
R=Path(__file__).resolve().parents[1];O=R/"results/uniform-k4-tensor-gate-001/requests-001";O.mkdir()
def req(path,body=None,headers=None,timeout=180):
 r=urllib.request.Request("http://127.0.0.1:18011"+path,data=None if body is None else json.dumps(body).encode(),headers={"Content-Type":"application/json",**(headers or {})})
 with urllib.request.urlopen(r,timeout=timeout) as f:return json.load(f)
def idle():
 with urllib.request.urlopen("http://127.0.0.1:18011/metrics",timeout=10) as f:s=f.read().decode()
 vals=[float(x.split()[-1]) for x in s.splitlines() if x.startswith(("vllm:num_requests_running{","vllm:num_requests_waiting{"))]
 assert len(vals)==8 and not any(vals),vals
 return s

(O/"idle-before.txt").write_text(idle())
bar=threading.Barrier(64)
def one(i):
 body={"model":"deepseek-v4-flash","prompt":"Write complete Python code with tests for algorithm "+str(i)+": "+["merge sort","Dijkstra shortest paths","LRU cache","binary search tree"][i%4]+". Explain each step.\n","max_tokens":128,"temperature":0,"seed":42,"ignore_eos":True,"return_token_ids":True,"cache_salt":"uniform-tensor-gate-001-"+str(i)}
 bar.wait()
 try:
  x=req("/v1/completions",body,{"X-data-parallel-rank":str(i%4)},timeout=360)
  assert x["usage"]["completion_tokens"]==128 and x["usage"]["prompt_tokens_details"]["cached_tokens"]==0
  out={"index":i,"response":x}
 except Exception as e:
  out={"index":i,"error":type(e).__name__,"message":str(e)}
  if isinstance(e,urllib.error.HTTPError):out["body"]=e.read().decode()[:3000]
 (O/(str(i)+".json")).write_text(json.dumps(out));return out
with concurrent.futures.ThreadPoolExecutor(64) as pool:rows=list(pool.map(one,range(64)))
summary={"requests":64,"errors":sum("error" in x for x in rows),"formal_benchmark":False}
(O/"summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
(O/"idle-after.txt").write_text(idle())
if summary["errors"]:raise SystemExit(2)
