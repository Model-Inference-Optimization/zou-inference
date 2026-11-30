"""Single official Synthetic C64 screen; unchanged profile and owned endpoint."""
from pathlib import Path
import sys,json,urllib.request,urllib.error,time,re,hashlib,datetime
ROOT=Path("/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127")
AUTH=Path("/home/zoujiarui/aiinfra/task4/docs/private-handoff/2026-11-21/bench-auth.json")
ARTIFACTS=("result.json","runner.json","requests.jsonl","runner.log","report.html","chart.png","config.toml","benchmark.json")
TERMINAL={"completed","failed","cancelled","canceled"}
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def save(path,obj):
    with Path(path).open("xb") as f:f.write(json.dumps(obj,indent=2).encode())
def run(service,name):
    auth=json.loads(AUTH.read_text());secrets=[auth["bench_api_token"],auth["model_gateway_key"]]
    def redact(raw):
        for value in secrets:raw=raw.replace(value.encode(),b"[REDACTED]")
        return raw
    def api(path,body=None,timeout=45):
        req=urllib.request.Request(auth["bench_url"].rstrip("/")+path,data=None if body is None else json.dumps(body).encode(),headers={"Authorization":"Bearer "+auth["bench_api_token"],"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=timeout) as res:return res.read()
    def get(path,timeout=45):
        for attempt in range(4):
            try:return api(path,timeout=timeout)
            except (TimeoutError,ConnectionError,urllib.error.URLError):
                if attempt==3:raise
                time.sleep(2**attempt)
    cfg=ROOT/"configs"/(service+".json");launch=ROOT/"results"/service/"launch.json"
    launched=json.loads(launch.read_text());pid=launched["pid"]
    if not (Path("/proc")/str(pid)).exists():raise RuntimeError("Owned model process missing")
    urls=re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com",(ROOT/"results/tunnel.log").read_text())
    if not urls:raise RuntimeError("No owned tunnel URL")
    url=urls[0]+"/v1";out=ROOT/"results"/service/name;out.mkdir(exist_ok=True)
    if (out/"submission.json").exists():
        rec=json.loads((out/"submission.json").read_text());job=rec["job_id"]
        if rec["url"]!=url or rec["service"]!=service:raise RuntimeError("Saved job identity changed")
    else:
        if (out/"submission-intent.json").exists():raise RuntimeError("Ambiguous POST preserved; no automatic retry")
        for endpoint in ("http://127.0.0.1:18011/v1/models",url+"/models"):
            headers={"Authorization":"Bearer "+auth["model_gateway_key"]} if endpoint.startswith("https") else {}
            with urllib.request.urlopen(urllib.request.Request(endpoint,headers=headers),timeout=25) as res:
                data=json.load(res);assert any(m["id"]=="deepseek-v4-flash" for m in data["data"])
        raw=get("/v1/profiles");(out/"profiles.json").write_bytes(redact(raw))
        profile=next(p for p in json.loads(raw)["profiles"] if p["id"]=="synthetic-v1")
        assert profile["sha256"]=="827e3f91f5f3279efe253243364a38c836112fe48f501eb1f48aa045024cbaaf","Changed profile requires new baseline"
        jobs=json.loads(get("/v1/jobs?limit=50"))["jobs"]
        if any(j.get("status") not in TERMINAL and j.get("spec",{}).get("url")==url for j in jobs):raise RuntimeError("Owned endpoint has active benchmark")
        with urllib.request.urlopen("http://127.0.0.1:18011/metrics",timeout=10) as res:(out/"metrics-before.txt").write_bytes(res.read())
        body=dict(profile="synthetic-v1",concurrency=[64],continuous_usage=True,url=url,model="deepseek-v4-flash",gpus=4,api_key=auth["model_gateway_key"])
        public=dict(body,api_key="[REDACTED]")
        save(out/"service-lock.json",dict(service=service,launch=launched,config_sha256=sha(cfg.read_bytes()),sitecustomize_sha256=sha((ROOT/"runtime/sitecustomize.py").read_bytes()),physical_gpus=[0,1,2,3],classification="C64 subset screen; not full suite"))
        save(out/"submission-intent.json",dict(utc=now(),request=public,post_retry=False))
        raw=api("/v1/jobs",body=body,timeout=60);response=json.loads(raw);job=response["id"]
        assert re.fullmatch("[0-9a-f]{32}",job)
        save(out/"submission.json",dict(job_id=job,url=url,service=service,utc=now(),request=public,response=json.loads(redact(raw))))
        print(json.dumps(dict(phase="submitted",job_id=job,service=service)),flush=True)
    while True:
        raw=get("/v1/jobs/"+job+"?wait_s=30");status=json.loads(raw);assert status["id"]==job
        spec=status.get("spec",{});assert spec.get("profile")=="synthetic-v1" and spec.get("url")==url and spec.get("concurrency")==[64]
        (out/"latest-status.json").write_bytes(redact(raw))
        print(json.dumps(dict(utc=now(),job_id=job,status=status["status"],progress=status.get("progress"))),flush=True)
        if status["status"] in TERMINAL:break
    if not (out/"terminal-status.json").exists():(out/"terminal-status.json").write_bytes(redact(raw))
    manifest=[]
    for name in ARTIFACTS:
        path=status.get("artifacts",{}).get(name)
        if not isinstance(path,str) or not path.startswith("/v1/jobs/"+job+"/artifacts/"):raise RuntimeError("Missing/cross-job artifact: "+name)
        raw=get(path,timeout=90);stored=redact(raw);target=out/name
        if name=="chart.png" and raw!=stored:raise RuntimeError("Credential pattern in binary")
        if target.exists():assert target.read_bytes()==stored
        else:target.write_bytes(stored)
        manifest.append(dict(name=name,bytes=len(stored),source_sha256=sha(raw),stored_sha256=sha(stored),redacted=stored!=raw))
    if not (out/"artifact-manifest.json").exists():save(out/"artifact-manifest.json",manifest)
    try:
        with urllib.request.urlopen("http://127.0.0.1:18011/metrics",timeout=10) as res:(out/"metrics-after.txt").write_bytes(res.read())
    except (OSError,urllib.error.URLError):pass
    print(json.dumps(dict(phase="collected",job_id=job,status=status["status"],directory=str(out),artifacts=len(manifest))),flush=True)
if __name__=="__main__":
    try:run(sys.argv[1],sys.argv[2])
    except Exception as exc:
        print(json.dumps(dict(controller_error=type(exc).__name__,message=str(exc) if isinstance(exc,(RuntimeError,AssertionError)) else "See retained service logs")),flush=True)
        raise SystemExit(2)
