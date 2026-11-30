#!/usr/bin/env python3
"""Candidate-only functional checks; never a throughput benchmark.

Safe to import. --plan-only validates stored config and writes a plan, with no
network/process/GPU activity. Live mode is explicit and rejects a baseline run.
"""
from pathlib import Path
import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
import os
import re
import threading
import time
import urllib.request
import uuid

ROOT=Path("/home/zoujiarui/aiinfra/task4")
# Reuse the exact explicit template allowlist and configuration checks.
# Importing this helper performs no process, network, runtime or GPU operation.
_launcher_spec = importlib.util.spec_from_file_location(
    "task4_workload_launch_validation", Path(__file__).with_name("launch_workload_candidate.py"))
_launcher = importlib.util.module_from_spec(_launcher_spec)
_launcher_spec.loader.exec_module(_launcher)
TEMPLATE = _launcher.TEMPLATE
SUPPORTED_TEMPLATES = _launcher.SUPPORTED_TEMPLATES
COMBINATION_TEMPLATE = _launcher.COMBINATION_TEMPLATE
BASE="http://127.0.0.1:8001"
SCHEDULER="task4_workload_router.scheduler.WorkloadAsyncScheduler"
TAG="[task4-workload] "
NOTE=("A distributed database receives a transaction and parses its statements. "
      "The planner selects indexes, the workers read records, and a cache avoids "
      "repeating earlier reads. Locks protect concurrent updates. A write ahead "
      "log makes committed changes durable, while recovery restores consistency. "
      "The scheduler balances short interactive requests with larger analytical "
      "jobs. Measuring waiting time separately from execution helps identify "
      "whether queueing, memory traffic, computation, or communication is limiting "
      "performance. This paragraph records a design decision rather than an instruction.")
EXACT=[("What is 17 multiplied by 23? Reply with only the integer.", "391"),
       ('Sort 9, 2, 5 in ascending order. Reply with only "2,5,9".',"2,5,9"),
       ('What is the capital of France? Reply with only "Paris".',"Paris"),
       ('Return only valid JSON with key ok and boolean value true.',{"ok":True})]

def load_candidate(run_id,root=ROOT,template_name=TEMPLATE):
    if template_name not in SUPPORTED_TEMPLATES:
        raise ValueError("Unsupported template name")
    prefix = SUPPORTED_TEMPLATES[template_name]
    if not isinstance(run_id,str) or not re.fullmatch(re.escape(prefix)+r"-[A-Za-z0-9_-]+",run_id):
        raise ValueError("Generated run id must match the explicitly selected supported template")
    root=Path(root).resolve();out=root/"results"/run_id
    launch=json.loads((out/"launch.json").read_text())
    cfg=json.loads((out/"effective-config.json").read_text())
    # Generated ids differ from template ids; validate the substantive config
    # using the same selected template without weakening any activation checks.
    reviewed=copy.deepcopy(cfg)
    reviewed["id"]=prefix
    _launcher.validate_template(reviewed,root,template_name)
    env=cfg.get("environment",{})
    if cfg.get("id")!=run_id or launch.get("id")!=run_id:
        raise ValueError("Launch/config/run id mismatch")
    if cfg.get("gpu_ids")!=[4,5,6,7] or launch.get("gpu_ids")!=[4,5,6,7]:
        raise ValueError("Unexpected GPU allocation")
    for key,value in (("CUDA_VISIBLE_DEVICES","4,5,6,7"),("TASK4_RUNTIME","1"),
        ("TASK4_WORKLOAD_ROUTER","1"),("TASK4_PREFIX_AFFINITY","0"),("TASK3_PHASE_COORD","0")):
        if env.get(key)!=value:raise ValueError("Incorrect candidate switch "+key)
    argv=cfg["argv"]
    if argv.count("--scheduler-cls")!=1 or argv[argv.index("--scheduler-cls")+1]!=SCHEDULER:
        raise ValueError("Native workload scheduler not configured")
    if argv.count("--api-server-count")!=1 or argv[argv.index("--api-server-count")+1]!="1":
        raise ValueError("Single API frontend required")
    generation=env.get("TASK4_LAUNCH_GENERATION","")
    if not re.fullmatch(r"[0-9a-f]{32}",generation):
        raise ValueError("Expected launcher-generated UUID hex generation")
    snapshot_root=Path(env["TASK4_WORKLOAD_SNAPSHOT_ROOT"]).resolve()
    if not snapshot_root.is_relative_to(out.resolve()):
        raise ValueError("Snapshot root must belong to requested candidate run")
    if Path(cfg["log"]).resolve()!=out/"service.log":
        raise ValueError("Wrong log path")
    if int(launch["pid"])<=0:raise ValueError("Invalid launch PID")
    for key,value in (("TASK4_WORKLOAD_GENERATION",generation),
                      ("TASK4_WORKLOAD_SNAPSHOT_DIR",str(snapshot_root/generation))):
        if key in env and env[key]!=value:raise ValueError("Stale derived field "+key)
    if template_name == COMBINATION_TEMPLATE:
        index=argv.index("--profiler-config")+1
        if Path(json.loads(argv[index])["torch_profiler_dir"]).resolve()!=out/"profiles":
            raise ValueError("Combined candidate profiler output belongs to a different run")
    return {"root":root,"out":out,"launch":launch,"config":cfg,"generation":generation,
            "snapshot_dir":snapshot_root/generation,"template_name":template_name}

def build_plan(context,nonce=None):
    nonce=uuid.uuid4().hex if nonce is None else nonce
    salt="task4-functional-"+nonce
    return {"run":context["config"]["id"],"generation":context["generation"],
        "template":context["template_name"],
        "utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "score_use":"functional activation only; not official benchmark",
        "nonce":nonce,"salts":{"history":salt+"-history","isolated":salt+"-isolated",
                              "cancel":salt+"-cancel"},
        "steps":[*({"name":"exact-rank-"+str(rank),"rank":rank,"prompt":prompt,
                   "expected":expected,"max_tokens":32,"salt":salt+"-exact-"+str(rank)}
                  for rank,(prompt,expected) in enumerate(EXACT)),
                 {"name":"history-cold","rank":None,"target_prompt_tokens":[8192,16384],"max_tokens":48},
                 {"name":"history-expanded","rank":None,"max_tokens":48},
                 {"name":"history-isolated","rank":None,"max_tokens":48},
                 {"name":"stream-cancel","rank":None,"max_tokens":512,"cancel_after_content_chunks":2}],
        "quality_scope":"Four narrow exact-answer checks plus coherent nonempty history responses; no open-ended byte identity requirement, no full model-quality equivalence.",
        "pending_observability":"No API exposes frontend pending; sparse route logs cannot prove final pending zero after <128 requests. Report this as unverified, separately from exact final scheduler active/orphan empty checks.",
        "live_execution":False}

def body(prompt,salt,max_tokens=48):
    return {"model":"deepseek-v4-flash","messages":[{"role":"user","content":prompt}],
            "temperature":0,"max_tokens":max_tokens,"stream":False,
            "chat_template_kwargs":{"thinking":False},"cache_salt":salt}

def json_http(path,payload=None,rank=None,timeout=180):
    headers={"Content-Type":"application/json"}
    if rank is not None:headers["X-data-parallel-rank"]=str(rank)
    req=urllib.request.Request(BASE+path,data=json.dumps(payload).encode() if payload is not None else None,headers=headers)
    with urllib.request.urlopen(req,timeout=timeout) as response:
        raw=response.read()
        return {"status":response.status,"data":json.loads(raw) if raw else None}

def route_records(log):
    records=[]
    for line in Path(log).read_text(errors="replace").splitlines():
        if TAG in line:
            try:
                record=json.loads(line.split(TAG,1)[1])
                if "counts" in record:records.append(record)
            except (ValueError,TypeError):continue
    return records

def live_process(pid,context,check_descendant=True,proc_root=Path("/proc")):
    proc=Path(proc_root)/str(pid)
    if proc.stat().st_uid!=os.getuid():raise ValueError("Unexpected process owner")
    env=dict(item.split(b"=",1) for item in (proc/"environ").read_bytes().split(b"\0") if b"=" in item)
    root_pid=context["launch"]["pid"]
    expected_generation=context["generation"].encode()
    expected_snapshot=str(context["snapshot_dir"]).encode()
    if pid==root_pid:
        # /proc exposes the initial exec environment. The API bootstrap adds
        # workload fields later, so root identity comes from the launch UUID.
        if env.get(b"TASK4_LAUNCH_GENERATION")!=expected_generation:
            raise ValueError("Live root launch generation mismatch")
    else:
        # vLLM filters the spawned worker environment: derived workload fields
        # survive while TASK4_LAUNCH_GENERATION may not. Require BOTH identities;
        # ancestry, owner, GPU and feature checks below remain independent.
        if env.get(b"TASK4_WORKLOAD_GENERATION")!=expected_generation:
            raise ValueError("Live descendant workload generation mismatch")
        if env.get(b"TASK4_WORKLOAD_SNAPSHOT_DIR")!=expected_snapshot:
            raise ValueError("Live descendant snapshot directory mismatch")
        if (b"TASK4_LAUNCH_GENERATION" in env
                and env[b"TASK4_LAUNCH_GENERATION"]!=expected_generation):
            raise ValueError("Live descendant conflicting launch generation")
    for key,expected in ((b"TASK4_WORKLOAD_GENERATION",expected_generation),
                         (b"TASK4_WORKLOAD_SNAPSHOT_DIR",expected_snapshot)):
        if key in env and env[key]!=expected:
            raise ValueError("Live process conflicting derived identity: "+key.decode())
    if env.get(b"CUDA_VISIBLE_DEVICES")!=b"4,5,6,7":
        raise ValueError("Live process GPU selection mismatch")
    for key,value in (("TASK4_WORKLOAD_ROUTER","1"),("TASK4_PREFIX_AFFINITY","0"),
                      ("TASK3_PHASE_COORD","0")):
        if env.get(key.encode(),b"").decode()!=value:
            raise ValueError("Live process candidate switch mismatch: "+key)
    if context.get("template_name")==COMBINATION_TEMPLATE:
        for key,value in (("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True"),
                          ("TASK4_WORKLOAD_REQUEST_EVENTS","1")):
            if env.get(key.encode(),b"").decode()!=value:
                raise ValueError("Live combined-candidate switch mismatch: "+key)
    if pid==context["launch"]["pid"]:
        command=(proc/"cmdline").read_bytes().split(b"\0")
        if context.get("template_name")==COMBINATION_TEMPLATE and command.count(b"--enable-cumem-allocator")!=1:
            raise ValueError("Live combined candidate lacks its cumem allocator flag")
        if SCHEDULER.encode() not in command:
            raise ValueError("Live API process is not running candidate scheduler")
    if check_descendant and pid!=context["launch"]["pid"]:
        cursor=pid
        for _ in range(12):
            if cursor==context["launch"]["pid"]:break
            status=(Path(proc_root)/str(cursor)/"status").read_text()
            cursor=int(re.search(r"^PPid:\s*(\d+)",status,re.M).group(1))
            if cursor<=1:raise ValueError("Snapshot publisher not part of selected launch")
        else:raise ValueError("Process ancestry too deep")
    return True

def snapshots(context,require_fresh_active=True):
    result={}
    for rank in range(4):
        row=json.loads((context["snapshot_dir"]/f"rank-{rank}.json").read_text())
        if row.get("schema")!=2 or row.get("rank")!=rank or row.get("generation")!=context["generation"]:
            raise ValueError("Snapshot identity/schema mismatch")
        live_process(row["pid"],context)
        if set(row["requests"])&set(row["orphan_requests"]):
            raise ValueError("Snapshot active/orphan overlap")
        if sum(row["orphan_requests"].values())!=row["orphan_prefill"]:
            raise ValueError("Snapshot orphan aggregate mismatch")
        age=time.monotonic()-row["time"]
        if age<0 or (require_fresh_active and age>2 and (row["requests"] or row["orphan_requests"])):
            raise ValueError("Active snapshot stale")
        result[str(rank)]=row
    return result

def validate_clear(rows):
    return all(not row["requests"] and not row["orphan_requests"] and row["orphan_prefill"]==0
               for row in rows.values())

def cancel_drained(rows, cancel_rank, closed_monotonic):
    return (cancel_rank is not None and cancel_rank in rows and validate_clear(rows)
            and rows[cancel_rank]["time"] >= closed_monotonic)

def cached_tokens(response):
    usage=response.get("usage",{})
    details=usage.get("prompt_tokens_details")
    if not isinstance(details,dict) or "cached_tokens" not in details:
        raise ValueError("Missing actual prompt cache usage")
    return int(details["cached_tokens"])

def exact_correct(text,expected):
    if isinstance(expected,dict):
        try:return json.loads(text.strip())==expected
        except ValueError:return False
    return text.strip()==expected

class SnapshotRecorder:
    """Records scalar counts and request IDs only; no prompt copies in telemetry."""
    def __init__(self,context):
        self.context=context;self.rows=[];self.stop_event=threading.Event()
        self.thread=threading.Thread(target=self.collect,daemon=True)
    def collect(self):
        while not self.stop_event.is_set():
            event={"monotonic":time.monotonic(),"ranks":{}}
            for rank in range(4):
                try:
                    row=json.loads((self.context["snapshot_dir"]/f"rank-{rank}.json").read_text())
                    event["ranks"][str(rank)]={"sequence":row["sequence"],"age_s":time.monotonic()-row["time"],
                        "active":len(row["requests"]),"orphan":row["orphan_prefill"],
                        "remaining":sum(v["remaining"] for v in row["requests"].values())}
                except (OSError,ValueError,KeyError):pass
            self.rows.append(event)
            self.stop_event.wait(.05)
    def __enter__(self):self.thread.start();return self
    def __exit__(self,*args):self.stop_event.set();self.thread.join(timeout=1)

def calibrated_history(plan,records):
    repeats=160
    for attempt in range(4):
        text=("These are archived design notes for a database system.\n"+
              "\n".join(f"Record {i+1}: {NOTE}" for i in range(repeats))+
              "\nSummarize the main scheduling tradeoff in one sentence.")
        request=body(text,plan["salts"]["history"])
        token_request={k:request[k] for k in ("model","messages","chat_template_kwargs")}
        got=json_http("/tokenize",token_request)
        count=int(got["data"]["count"])
        # Actual text submitted to inference is the same text counted here.
        records.append({"stage":"tokenize-history","attempt":attempt,"request":token_request,
                        "response":{"count":count,"max_model_len":got["data"]["max_model_len"]}})
        if 8192<=count<=16384:return request,count
        repeats=max(1,min(600,int(repeats*11000/max(count,1))))
    raise ValueError("Could not construct 8K-16K token real-text input")

def cancel_stream(request):
    request=copy.deepcopy(request);request.update(stream=True,max_tokens=512,ignore_eos=True)
    request["stream_options"]={"include_usage":True}
    req=urllib.request.Request(BASE+"/v1/chat/completions",data=json.dumps(request).encode(),
                               headers={"Content-Type":"application/json"})
    events=[];chunks=0;natural_done=False;started=time.monotonic()
    with urllib.request.urlopen(req,timeout=90) as response:
        while time.monotonic()-started<20:
            line=response.readline()
            if not line:break
            if not line.startswith(b"data:"):continue
            value=line[5:].strip()
            if value==b"[DONE]":natural_done=True;break
            event=json.loads(value);events.append(event)
            for choice in event.get("choices",[]):
                if choice.get("finish_reason") is not None:natural_done=True
                if choice.get("delta",{}).get("content"):chunks+=1
            if chunks>=2:break
        # Closing while generator is still active exercises actual client abort.
    return {"request":request,"events":events,"content_chunks":chunks,
            "cancelled_before_finish":chunks>=2 and not natural_done,
            "seconds_until_close":time.monotonic()-started,"closed_monotonic":time.monotonic()}

def execute(context,plan):
    report={**plan,"live_execution":True,"passed":False,"checks":{},"requests":[]}
    output=context["out"]/("workload-smoke-"+plan["nonce"])
    output.mkdir(exist_ok=False)
    records=report["requests"]
    log=context["out"]/"service.log"
    recorder=None
    try:
        live_process(context["launch"]["pid"],context)
        health=json_http("/health",timeout=5)
        report["health"]=health["status"]
        before=snapshots(context);report["snapshots_before"]=before
        if not validate_clear(before):raise ValueError("Candidate has active work; smoke requires idle service")
        prior=route_records(log);report["route_before"]=prior[-1] if prior else None
        # The wrapper logs every request only for its first eight requests. Use
        # that bounded observability instead of sending 128 artificial requests.
        if prior and prior[-1]["counts"].get("requests",0)!=0:
            raise ValueError("Fresh candidate required to verify all 8 route markers")
        report["checks"]["health_ok"]=health["status"]==200
        with SnapshotRecorder(context) as recorder:
            for step in plan["steps"][:4]:
                request=body(step["prompt"],step["salt"],step["max_tokens"])
                got=json_http("/v1/chat/completions",request,step["rank"])
                response=got["data"];text=response["choices"][0]["message"].get("content","")
                ok=exact_correct(text,step["expected"])
                records.append({"stage":step["name"],"rank":step["rank"],"request":request,"response":response,"exact_answer_passed":ok})
            history,count=calibrated_history(plan,records)
            cold=json_http("/v1/chat/completions",history)["data"]
            records.append({"stage":"history-cold","request":history,"response":cold,"tokenized_count":count})
            expanded=copy.deepcopy(history)
            expanded["messages"] += [
                {"role":"assistant","content":cold["choices"][0]["message"].get("content","")},
                {"role":"user","content":"Explain one consequence of that tradeoff for interactive latency in one sentence."}]
            hot=json_http("/v1/chat/completions",expanded)["data"]
            records.append({"stage":"history-expanded","request":expanded,"response":hot})
            isolated=copy.deepcopy(expanded);isolated["cache_salt"]=plan["salts"]["isolated"]
            other=json_http("/v1/chat/completions",isolated)["data"]
            records.append({"stage":"history-isolated","request":isolated,"response":other})
            cancel_request=body("Write a detailed explanation of database transaction processing, lock conflicts, "
                "buffer caching, recovery, and scheduling, with examples.",plan["salts"]["cancel"],512)
            cancelled=cancel_stream(cancel_request)
            records.append({"stage":"stream-cancel",**cancelled})
            final=None;deadline=time.monotonic()+30
            cancel_markers=route_records(log)
            cancel_rank=next((str(r["rank"]) for r in reversed(cancel_markers)
                              if r["counts"].get("requests")==8),None)
            drain_observed=False
            while time.monotonic()<deadline:
                final=snapshots(context,require_fresh_active=False)
                # Require a post-close publication on the cancellation rank; an
                # old empty snapshot from before dispatch is not drain evidence.
                if cancel_drained(final,cancel_rank,cancelled["closed_monotonic"]):
                    drain_observed=True;break
                time.sleep(.1)
            report["snapshots_after"]=final
        routes=route_records(log);report["route_records"]=routes
        marker={r["counts"].get("requests"):r for r in routes}
        report["checks"].update({
            "four_exact_answers":all(v["exact_answer_passed"] for v in records if "exact_answer_passed" in v),
            "four_forced_ranks":all(marker.get(rank+1,{}).get("rank")==rank for rank in range(4)),
            "all_eight_route_markers":all(i in marker for i in range(1,9)),
            "actual_history_tokens_8k_16k":8192<=cold["usage"]["prompt_tokens"]<=16384,
            "cold_cache_zero":cached_tokens(cold)==0,
            "expanded_cache_reused":cached_tokens(hot)>0,
            "isolated_cache_zero":cached_tokens(other)==0,
            "isolated_text_unchanged":isolated["messages"]==expanded["messages"],
            "history_outputs_nonempty":all(r["choices"][0]["message"].get("content","").strip() for r in (cold,hot,other)),
            "workload_routes_increased":bool(routes) and routes[-1]["counts"].get("workload_routes",0)>0,
            "expanded_route_has_prefix_match":marker.get(6,{}).get("matched_prefix_tokens",0)>0,
            "meaningful_stream_cancel":cancelled["cancelled_before_finish"],
            "final_scheduler_active_orphan_empty":final is not None and validate_clear(final),
            "cancel_drain_observed_after_close":drain_observed,
        })
        report["pending_observation"]={"last_logged_pending":routes[-1].get("pending") if routes else None,
            "final_pending_verified":False,"reason":plan["pending_observability"]}
        report["passed"]=all(report["checks"].values())
    except Exception as exc:
        report["error"]={"type":type(exc).__name__,"message":str(exc)}
    finally:
        if recorder is not None:
            (output/"snapshot-observations.json").write_text(json.dumps(recorder.rows,indent=2))
        (output/"report.json").write_text(json.dumps(report,indent=2))
        (output/"plan.json").write_text(json.dumps(plan,indent=2))
    return report,output

def main(argv=None,root=ROOT):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("run")
    ap.add_argument("--template",choices=tuple(SUPPORTED_TEMPLATES),default=TEMPLATE)
    ap.add_argument("--plan-only",action="store_true");args=ap.parse_args(argv)
    context=load_candidate(args.run,root,args.template);plan=build_plan(context)
    if args.plan_only:
        p=context["out"]/("workload-smoke-plan-"+plan["nonce"]+".json")
        p.write_text(json.dumps(plan,indent=2))
        print(json.dumps({"plan":str(p),"live_execution":False}));return 0
    report,output=execute(context,plan)
    print(json.dumps({"report":str(output/"report.json"),"passed":report["passed"],
                      "checks":report["checks"],"pending_verified":False},indent=2))
    return 0 if report["passed"] else 1

if __name__=="__main__":raise SystemExit(main())
