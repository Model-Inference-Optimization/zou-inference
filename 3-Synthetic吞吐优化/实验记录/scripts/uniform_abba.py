from pathlib import Path
import json,time,urllib.request,urllib.error,concurrent.futures,threading,hashlib
B=Path("/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127")
O=B/"results/uniform-k4-canary-001/diagnostic-abba-01";O.mkdir()
def req(path,body=None,headers=None,timeout=180):
 r=urllib.request.Request("http://127.0.0.1:18011"+path,data=None if body is None else json.dumps(body).encode(),headers={"Content-Type":"application/json",**(headers or {})})
 with urllib.request.urlopen(r,timeout=timeout) as f:return json.load(f)
def idle():
 with urllib.request.urlopen("http://127.0.0.1:18011/metrics",timeout=10) as f:s=f.read().decode()
 vals=[float(x.split()[-1]) for x in s.splitlines() if x.startswith(("vllm:num_requests_running{","vllm:num_requests_waiting{"))]
 assert len(vals)==8 and not any(vals),vals
 return s
for arm,enabled in [("A0",False),("B0",True),("B1",True),("A1",False)]:
 d=O/arm;d.mkdir();(d/"idle-before.txt").write_text(idle())
 (d/"toggle.json").write_text(json.dumps(req("/collective_rpc",{"method":"task3_uniform_k4_diagnostic_enabled","args":[enabled],"kwargs":{}})))
 barrier=threading.Barrier(64)
 def one(i):
  body={"model":"deepseek-v4-flash","prompt":"Write a complete Python implementation and tests for algorithm number "+str(i)+": "+["merge sort","Dijkstra shortest paths","LRU cache","binary search tree"][i%4]+". Include detailed explanations and examples.\n","max_tokens":1024,"temperature":0,"seed":42,"ignore_eos":True,"return_token_ids":True,"cache_salt":"uniform-abba01-"+arm+"-"+str(i)}
  barrier.wait();t=time.monotonic()
  try:
   data=req("/v1/completions",body,{"X-data-parallel-rank":str(i%4)})
   out={"index":i,"rank":i%4,"elapsed":time.monotonic()-t,"response":data}
  except Exception as e:
   out={"index":i,"error":type(e).__name__,"message":str(e)}
   if isinstance(e,urllib.error.HTTPError):out["body"]=e.read().decode()[:3000]
  (d/(str(i)+".json")).write_text(json.dumps(out));return out
 t=time.monotonic()
 with concurrent.futures.ThreadPoolExecutor(64) as pool:responses=list(pool.map(one,range(64)))
 time.sleep(1);(d/"idle-after.txt").write_text(idle())
 status=req("/collective_rpc",{"method":"task3_uniform_k4_status","args":[],"kwargs":{}})
 (d/"status.json").write_text(json.dumps(status))
 print(json.dumps({"arm":arm,"enabled":enabled,"elapsed":time.monotonic()-t,"errors":sum("error" in x for x in responses),"status":status}),flush=True)
 if any("error" in x for x in responses):raise RuntimeError("Diagnostic HTTP error")
 idle()
req("/collective_rpc",{"method":"task3_uniform_k4_diagnostic_enabled","args":[True],"kwargs":{}})
def ids(arm,i):return json.loads((O/arm/(str(i)+".json")).read_text())["response"]["choices"][0]["token_ids"]
pairs={}
for a,c in [("A0","A1"),("B0","B1"),("A0","B0"),("A1","B1")]:
 diffs=[]
 for i in range(64):
  x,y=ids(a,i),ids(c,i)
  if x!=y:diffs.append({"i":i,"first_diff":next((k for k,(l,r) in enumerate(zip(x,y)) if l!=r),min(len(x),len(y))),"nleft":len(x),"nright":len(y)})
 pairs[a+"-"+c]={"exact":64-len(diffs),"different":diffs}
(O/"comparison.json").write_text(json.dumps(pairs,indent=2))
print("COMPARISON",json.dumps(pairs),flush=True)
