"""Collect an existing owned benchmark job even when its model service is gone.
Default is local plan only. --execute performs read-only API calls, never POST.
"""
import argparse,datetime,hashlib,json,pathlib,re,ssl,time,urllib.request,urllib.error
ROOT=pathlib.Path("/home/zoujiarui/aiinfra/task4")
ARTIFACTS=("result.json","runner.json","requests.jsonl","runner.log","chart.png","report.html","config.toml","benchmark.json")
TERMINAL={"completed","failed","cancelled","canceled"}
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def save(p,obj):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open("x") as f:json.dump(obj,f,indent=2);f.write("\n")
def plan(directory):
 directory=pathlib.Path(directory).resolve()
 if not directory.is_relative_to(ROOT/"results") or directory.parent==ROOT/"results":raise ValueError("Expected a profile under a task4 results run")
 submission=read(directory/"submission.json");job=submission.get("job_id","")
 if not re.fullmatch(r"[0-9a-f]{32}",job):raise ValueError("Invalid saved job ID")
 if submission.get("service_run")!=directory.parent.name:raise ValueError("Saved service run mismatch")
 req=submission.get("request",{});stamp=read(directory/"service-lock.json");lock=read(directory.parent/"full-suite.lock.json")
 if stamp.get("full_suite_lock_sha256")!=sha((directory.parent/"full-suite.lock.json").read_bytes()) or stamp.get("snapshot")!=lock.get("snapshot"):raise ValueError("Saved stamp/lock mismatch")
 if req.get("url")!=lock.get("url") or req.get("model")!=lock.get("snapshot",{}).get("model") or req.get("gpus")!=4:raise ValueError("Saved request identity mismatch")
 return dict(directory=str(directory),job_id=job,request_identity={k:req.get(k) for k in ("url","model","gpus","profile","concurrency")},artifact_names=list(ARTIFACTS),network_requested=False,model_process_required=False,new_jobs_permitted=False)
class Client:
 def __init__(self,auth):self.auth=auth;self.ctx=ssl.create_default_context();self.secrets=[auth["bench_api_token"],auth["model_gateway_key"]]
 def get(self,path,timeout=60):
  if not path.startswith("/v1/jobs/") or ".." in path:raise ValueError("Unapproved recovery GET path")
  req=urllib.request.Request(self.auth["bench_url"].rstrip("/")+path,headers={"Authorization":"Bearer "+self.auth["bench_api_token"]},method="GET")
  with urllib.request.urlopen(req,context=self.ctx,timeout=timeout) as res:return res.read()
 def redact(self,raw):
  for value in self.secrets:raw=raw.replace(value.encode(),b"[REDACTED]")
  return raw
def status_identity(status,p):
 if status.get("id")!=p["job_id"]:raise ValueError("Returned job ID mismatch")
 spec=status.get("spec",{})
 for key,value in p["request_identity"].items():
  if spec.get(key)!=value:raise ValueError("Returned saved job request mismatch: "+key)
def collect_terminal(directory,p,status,client,observation=None):
 directory=pathlib.Path(directory);observation=observation or now().replace(":","");evidence=directory/("recovery-"+observation);evidence.mkdir(exist_ok=False)
 status_identity(status,p)
 if status.get("status") not in TERMINAL:raise ValueError("Not a terminal job")
 raw=json.dumps(status).encode();(evidence/"terminal-status.json").write_bytes(client.redact(raw))
 items=[]
 for name in ARTIFACTS:
  row=dict(name=name);target=directory/name;path=status.get("artifacts",{}).get(name)
  if not isinstance(path,str) or not path.startswith("/v1/jobs/"+p["job_id"]+"/artifacts/"):
   row.update(fetch_failed=True,reason="missing-or-invalid-terminal-artifact-map")
  else:
   try:
    raw=client.get(path,timeout=90);stored=client.redact(raw)
    row.update(source_sha256=sha(raw),stored_sha256=sha(stored),bytes=len(stored),redaction=raw!=stored)
    if name=="chart.png" and stored!=raw:raise ValueError("Secret pattern in binary artifact")
    if target.exists():
     if target.read_bytes()!=stored:row.update(fetch_failed=True,reason="existing-artifact-differs-preserved")
     else:row["existing_verified"]=True
    else:target.write_bytes(stored);row["newly_collected"]=True
   except Exception as exc:row.update(fetch_failed=True,reason=type(exc).__name__)
  if target.exists():row["existing_sha256"]=sha(target.read_bytes())
  items.append(row)
 save(evidence/"artifact-manifest.json",items)
 result=dict(observed_utc=now(),job_id=p["job_id"],terminal=status["status"],attempted_all_artifacts=len(items)==len(ARTIFACTS),complete=all(not x.get("fetch_failed") for x in items),missing_or_failed=[x["name"] for x in items if x.get("fetch_failed")],directory=str(directory),evidence=str(evidence),model_process_required=False)
 save(evidence/"summary.json",result)
 # Existing official manifests are immutable. Only fill missing manifest after
 # ALL artifacts are fetched/verified; incomplete evidence stays in recoverydir.
 if result["complete"] and not (directory/"artifact-manifest.json").exists():save(directory/"artifact-manifest.json",items)
 if not (directory/"terminal-status.json").exists():(directory/"terminal-status.json").write_bytes(client.redact(json.dumps(status).encode()))
 return result
def execute(p,client,poll_seconds=30):
 directory=pathlib.Path(p["directory"]);failures=0
 while True:
  try:
   raw=client.get("/v1/jobs/"+p["job_id"]+"?wait_s="+str(min(poll_seconds,30)),timeout=45);status=json.loads(raw);status_identity(status,p);failures=0
  except (urllib.error.URLError,TimeoutError,ConnectionError):
   failures+=1;print(json.dumps(dict(utc=now(),job_id=p["job_id"],observation_error=True,consecutive_reads=failures)),flush=True);time.sleep(min(2**min(failures,5),30));continue
  print(json.dumps(dict(utc=now(),job_id=p["job_id"],status=status["status"],phase=status.get("progress",{}).get("phase"))),flush=True)
  if status["status"] in TERMINAL:return collect_terminal(directory,p,status,client)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("directory",type=pathlib.Path);ap.add_argument("--execute",action="store_true");a=ap.parse_args();p=plan(a.directory)
 if not a.execute:print(json.dumps(p,indent=2));return 0
 auth=read(ROOT/"docs/private-handoff/2026-11-21/bench-auth.json");res=execute(p,Client(auth));print(json.dumps(res,indent=2));return 0 if res["complete"] else 2
if __name__=="__main__":raise SystemExit(main())
