"""Serialized full organization suite, gated on the completed local soak.
Secrets are read from the user-provided private handoff into memory only.
No automatic retry of ambiguous POSTs, no duplicate jobs, no harness changes.
"""
import argparse,datetime,hashlib,importlib.util,json,pathlib,ssl,subprocess,sys,time,urllib.request,urllib.error,os
ROOT=pathlib.Path("/home/zoujiarui/aiinfra/task4")
AUTH=ROOT/"docs/private-handoff/2026-11-21/bench-auth.json"
URL="https://series-prev-ireland-nails.trycloudflare.com/v1"
PROFILES=[("synthetic","synthetic-v1"),("prose","prose-v1"),("agentx","agentx-256k-v1")]
ARTIFACTS=["result.json","runner.json","requests.jsonl","runner.log","chart.png","report.html","config.toml","benchmark.json"]
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,obj):
 p=pathlib.Path(p);tmp=p.with_name(p.name+".tmp");tmp.write_text(json.dumps(obj,indent=2)+"\n");os.replace(tmp,p)
def load(name):
 sp=importlib.util.spec_from_file_location(name,ROOT/"scripts"/(name+".py"));m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
class Client:
 def __init__(self):
  self.auth=read(AUTH);self.base=self.auth["bench_url"].rstrip("/");self.context=ssl.create_default_context();self.secrets=[self.auth["bench_api_token"],self.auth["model_gateway_key"]]
 def redact(self,raw):
  for secret in self.secrets:raw=raw.replace(secret.encode(),b"[REDACTED]")
  return raw
 def api(self,path,body=None,timeout=45):
  req=urllib.request.Request(self.base+path,data=json.dumps(body).encode() if body is not None else None,headers={"Authorization":"Bearer "+self.auth["bench_api_token"],"Content-Type":"application/json"})
  with urllib.request.urlopen(req,context=self.context,timeout=timeout) as res:return res.read()
 def get(self,path,timeout=45):
  # Reads are retryable; a failure is observation failure, not a terminal job.
  delay=2
  for attempt in range(6):
   try:return self.api(path,timeout=timeout)
   except (urllib.error.URLError,TimeoutError,ConnectionError):
    if attempt==5:raise
    time.sleep(delay);delay=min(delay*2,20)
 def json(self,path):return json.loads(self.get(path))
 def store(self,path,data):pathlib.Path(path).write_bytes(self.redact(data))
def state(**updates):
 path=ROOT/"docs/state.json";s=read(path);s.update(updates,updated_utc=now());write(path,s)
def wait_soak(out,unit):
 while True:
  summary=out/"latest-mixed-soak.json"
  if summary.exists():
   result=read(summary)
   if not result.get("passed"):raise RuntimeError("Mixed-length soak did not pass; official submission withheld")
   return result
  live=subprocess.check_output(["systemctl","--user","show",unit,"-p","ActiveState","--value"],text=True).strip()
  if live not in ("active","activating"):raise RuntimeError("Soak handle terminal without summary; inspect exact process/log before any continuation")
  print(json.dumps(dict(utc=now(),phase="waiting-for-owned-soak",unit=unit)),flush=True);time.sleep(20)
def main(run,soak_unit):
 out=ROOT/"results"/run;guard=load("audit_full_benchmark_suite");client=Client()
 wait_soak(out,soak_unit)
 cfg=read(out/"effective-config.json");generation=cfg["environment"]["TASK4_LAUNCH_GENERATION"]
 v=load("verify_workload_candidate_spawn_20261121");context=dict(root=ROOT,out=out,config=cfg,launch=read(out/"launch.json"),generation=generation,snapshot_dir=out/"workload-snapshots"/generation,template_name=v.COMBINATION_TEMPLATE)
 if not v.validate_clear(v.snapshots(context)):raise RuntimeError("Active scheduler work before full suite")
 client.store(out/"profiles-before-official.json",client.get("/v1/profiles"));profile_rows=read(out/"profiles-before-official.json")["profiles"];profiles={p["id"]:p for p in profile_rows}
 anchor=read(ROOT/"results/candidate-next-operators-20261121T092213Z-66d32168d14c/full-suite.lock.json")
 assert {p:profiles[p]["sha256"] for _,p in PROFILES}==anchor["profile_sha256"],"Profile changed: separately label new baseline"
 lock_path=out/"full-suite.lock.json"
 if not lock_path.exists():
  lock=dict(schema_version=1,created_utc=now(),snapshot=guard.config_snapshot(out,live=True),url=URL,profile_sha256=anchor["profile_sha256"],runner_sha256=anchor["runner_sha256"],concurrency=[1,4,8,32,64])
  with lock_path.open("x") as f:json.dump(lock,f,indent=2);f.write("\n")
 else:lock=read(lock_path)
 assert guard.stable_snapshot(guard.config_snapshot(out,live=True))==guard.stable_snapshot(lock["snapshot"])
 gateway=urllib.request.Request(URL+"/models",headers={"Authorization":"Bearer "+client.auth["model_gateway_key"]})
 with urllib.request.urlopen(gateway,timeout=20) as response:assert response.status==200
 summaries=[]
 for label,profile_id in PROFILES:
  dest=out/(label+"-all-levels");dest.mkdir(exist_ok=True);submission=dest/"submission.json"
  if submission.exists():
   job=read(submission)["job_id"]
  else:
   if (dest/"submission-intent.json").exists():raise RuntimeError("Ambiguous prior POST intent; reconcile owned job instead of resubmitting")
   if not v.validate_clear(v.snapshots(context)):raise RuntimeError("Scheduler not idle before profile submission")
   snap=guard.config_snapshot(out,live=True)
   if guard.stable_snapshot(snap)!=guard.stable_snapshot(lock["snapshot"]) or snap["process"]!=lock["snapshot"]["process"]:raise RuntimeError("Source/process changed since full-suite lock")
   write(dest/"service-lock.json",dict(schema_version=1,captured_utc=now(),full_suite_lock_sha256=sha(lock_path.read_bytes()),snapshot=snap))
   # Refuse any currently active job pointing at our endpoint.
   current=client.json("/v1/jobs?limit=50")["jobs"]
   if any(j.get("status") not in ("completed","failed","cancelled","canceled") and j.get("spec",{}).get("url")==URL for j in current):raise RuntimeError("Existing active owned-endpoint job must be reconciled")
   body=dict(profile=profile_id,url=URL,model="deepseek-v4-flash",gpus=4,concurrency=[1,4,8,32,64],continuous_usage=True,api_key=client.auth["model_gateway_key"])
   redacted=dict(body,api_key="[REDACTED]");write(dest/"submission-request.json",redacted);write(dest/"submission-intent.json",dict(created_utc=now(),request=redacted,service_run=run,post_retries_permitted=False))
   response_raw=client.api("/v1/jobs",body=body,timeout=60);response=json.loads(response_raw);job=response["id"];(dest/"job-id.txt").write_text(job+"\n")
   record=dict(job_id=job,submitted_at_utc=now(),request=redacted,profile=profiles[profile_id],service_run=run,response=json.loads(client.redact(response_raw)))
   write(submission,record)
  state(status="official-suite-running",active_job=job,active_profile=profile_id,active_service=run,active_operator_screen=None)
  print(json.dumps(dict(utc=now(),profile=profile_id,job_id=job,phase="submitted-or-resumed")),flush=True)
  while True:
   raw=client.get("/v1/jobs/"+job+"?wait_s=30",timeout=45);status=json.loads(raw);client.store(dest/"latest-status.json",raw)
   progress={k:status.get("progress",{}).get(k) for k in ["phase","load","point_index","points_completed","requests_finished","requests_ok","elapsed_s","warmup_elapsed_s","inflight"]}
   print(json.dumps(dict(utc=now(),job_id=job,status=status["status"],progress=progress)),flush=True)
   if status["status"] in ("completed","failed","cancelled","canceled"):
    client.store(dest/"terminal-status.json",raw);break
   # Never infer terminal state from a local timeout or progress text.
  manifest=[]
  for name in ARTIFACTS:
   artifact_path=status.get("artifacts",{}).get(name)
   if not isinstance(artifact_path,str) or not artifact_path.startswith("/v1/jobs/"+job+"/artifacts/"):raise RuntimeError("Missing or cross-job terminal artifact mapping: "+name)
   raw=client.get(artifact_path,timeout=90);stored=client.redact(raw)
   if name=="chart.png" and stored!=raw:raise RuntimeError("Unexpected credential bytes in binary artifact")
   path=dest/name
   if path.exists() and path.read_bytes()!=stored:raise RuntimeError("Refuse overwriting changed raw artifact: "+name)
   path.write_bytes(stored);manifest.append(dict(name=name,bytes=len(stored),source_sha256=sha(raw),stored_sha256=sha(stored),redaction_or_json_formatting=stored!=raw))
  write(dest/"artifact-manifest.json",manifest)
  benchmark=read(dest/"benchmark.json")
  # Schema depends on runner; retain returned object and recursively find identities.
  runner_hashes=[]
  def find(value):
   if isinstance(value,dict):
    for k,x in value.items():
     if k in ("runner_sha256","runner_binary_sha256") and isinstance(x,str):runner_hashes.append(x)
     elif isinstance(x,(dict,list)):find(x)
   elif isinstance(value,list):
    for x in value:find(x)
  find(benchmark)
  if not runner_hashes or any(x!=lock["runner_sha256"] for x in runner_hashes):
   write(out/"contract-drift.json",dict(expected_runner=lock["runner_sha256"],observed_runner=runner_hashes,profile=profile_id,job=job,note="New runner baseline required, no gain comparison or next-profile submission"));raise RuntimeError("Runner identity changed or missing; inspect actual benchmark contract")
  accounting=guard.audit_directory(dest);write(dest/"full-point-accounting.json",accounting);summaries.append(dict(profile=profile_id,job_id=job,passed=accounting["passed"]))
  if status["status"]!="completed":raise RuntimeError("Owned official job ended unsuccessfully; artifacts preserved")
  if not v.validate_clear(v.snapshots(context)):raise RuntimeError("Scheduler not drained after completed profile")
  print(json.dumps(dict(utc=now(),phase="profile-collected",profile=profile_id,job_id=job,strict_accounting_pass=accounting["passed"])),flush=True)
 # Reuse the complete suite auditor, with one immutable config and exact three jobs.
 args=argparse.Namespace(suite=run,entry=["synthetic=synthetic-all-levels","prose=prose-all-levels","agentx=agentx-all-levels"])
 audit=guard.suite_audit(args);write(out/"full-suite-audit.json",audit);write(out/"official-controller-summary.json",dict(finished_utc=now(),profiles=summaries,audit_passed=audit["passed"],audit=str(out/"full-suite-audit.json")))
 state(status="official-suite-collected" if audit["passed"] else "official-suite-collected-with-failures",active_job=None,active_profile=None)
 print(json.dumps(dict(utc=now(),phase="all-profiles-collected",passed=audit["passed"])),flush=True)
 return 0 if audit["passed"] else 1
if __name__=="__main__":
 try:raise SystemExit(main(sys.argv[1],sys.argv[2]))
 except Exception as exc:
  # Avoid exception body/headers; only our controlled exception text or type.
  msg=str(exc) if isinstance(exc,(RuntimeError,AssertionError)) else type(exc).__name__
  print(json.dumps(dict(utc=now(),controller_error=msg)),flush=True);raise SystemExit(2)
