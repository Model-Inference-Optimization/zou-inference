"""CPU-only external-ID/correlation attribution for task3 FP8 AgRs traces.

GPU kernel names alone never establish ownership. Opaque graph replay remains
unattributed unless an exact graph/context/node already has a semantic anchor
in the SAME trace. Name-only hypotheses are reported separately.
"""
from __future__ import annotations
import argparse, bisect, collections, gzip, hashlib, json, statistics
from pathlib import Path

SOURCE_OP="task3_agrs_fp8::source_quant"
MOE_OPS=("task3_agrs_fp8::dynamic_launch","task3_b12x::tp_moe_dynamic_mapped_launch","b12x::tp_moe_dynamic_launch","b12x::tp_moe_micro_launch")
CPU_CATS={"cpu_op","user_annotation","python_function"}
RUNTIME_CATS={"cuda_runtime","cuda_driver"}
GPU_CATS={"kernel","gpu_memcpy","gpu_memset"}

def positive(value):
    try:n=int(value)
    except (TypeError,ValueError):return None
    return n if n>0 else None

def ext(event):return positive(event.get("args",{}).get("External id"))
def corr(event):return positive(event.get("args",{}).get("correlation"))
def interval(event):return float(event["ts"]),float(event["ts"])+float(event["dur"])
def union(intervals):
    out=[]
    for a,b in sorted(intervals):
        if b<=a:continue
        if out and a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
        else:out.append([a,b])
    return out

def length(intervals):return sum(b-a for a,b in union(intervals))
def overlap(a,b):
    a,b=union(a),union(b);i=j=0;total=0
    while i<len(a) and j<len(b):
        total+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1]<=b[j][1]:i+=1
        else:j+=1
    return total

def summary(values):
    if not values:return {"count":0,"sum_us":0,"median_us":None,"p95_us":None}
    s=sorted(values)
    return {"count":len(s),"sum_us":sum(s),"median_us":statistics.median(s),"p95_us":s[int((len(s)-1)*.95)],"max_us":s[-1]}

def graph_key(event):
    args=event.get("args",{});g=positive(args.get("graph id"));n=positive(args.get("graph node id"))
    if not g or not n:return None
    return (str(args.get("device",event.get("pid"))),str(args.get("context")),g,n)

def collective_kind(name):
    text=name.lower().replace("_","")
    if "allgather" in text:return "ag"
    if "reducescatter" in text:return "rs"
    if "allreduce" in text:return "ar"
    if "nccl" in text:return "other_collective"
    return None

def build_cpu(events):
    cpus=[(i,e) for i,e in enumerate(events) if e.get("ph")=="X" and e.get("cat") in CPU_CATS and e.get("dur",0)>0]
    threads=collections.defaultdict(list);by_ext=collections.defaultdict(list);parents={}
    for i,e in cpus:
        threads[(e.get("pid"),e.get("tid"))].append((i,e))
        if ext(e):by_ext[ext(e)].append(i)
    for rows in threads.values():
        stack=[]
        for i,e in sorted(rows,key=lambda row:(row[1]["ts"],-row[1]["dur"])):
            a,b=interval(e)
            while stack and (a>=interval(events[stack[-1]])[1] or b>interval(events[stack[-1]])[1]+.001):stack.pop()
            if stack:parents[i]=stack[-1]
            stack.append(i)
    def chain(i):
        out=[]
        while i is not None:
            out.append(i);i=parents.get(i)
        return out
    source_scopes=set()
    for i,e in cpus:
        if e.get("name")==SOURCE_OP:
            for ancestor in chain(i):
                if "moe_forward" in events[ancestor].get("name","").lower():source_scopes.add(ancestor)
    return cpus,by_ext,parents,chain,source_scopes

def semantic(events,chain,source_scopes,kernel,declared):
    names=[events[i].get("name","") for i in chain]
    if SOURCE_OP in names:return "source_quant","exact_source_quant_cpu_op"
    if any(n in MOE_OPS for n in names):return "b12x_moe","exact_b12x_launch_cpu_op"
    scope=next((i for i in chain if "moe_forward" in events[i].get("name","").lower()),None)
    collective=collective_kind(kernel.get("name",""))
    # Kernel text describes operation kind only AFTER CPU ownership is proven.
    # AG does not encode its tensor dtype; infer FP8 only from a source-quant
    # descendant in this exact MoE call or an explicit declared run contract.
    if scope is not None and collective:
        if collective=="ag":
            fp8=scope in source_scopes or declared=="fp8"
            return ("fp8_ag" if fp8 else "moe_ag"),"moe_cpu_scope_plus_nccl_operation_kind"
        if collective=="rs":
            dtype="bf16" in kernel.get("name","").lower()
            return ("bf16_rs" if dtype else "moe_rs_dtype_unknown"),"moe_cpu_scope_plus_nccl_operation_kind"
        return "moe_"+collective,"moe_cpu_scope_plus_nccl_operation_kind"
    # Collective-specific CPU annotations are semantic evidence, unlike a GPU
    # kernel name by itself. Keep unscoped collectives separate from MoE AgRs.
    if any(collective_kind(n) for n in names) and collective:
        return "unscoped_"+collective,"collective_cpu_scope_plus_nccl_operation_kind"
    return None,None

def analyze_payload(payload,*,declared="auto",example_limit=5):
    events=payload.get("traceEvents",[]) if isinstance(payload,dict) else payload
    cpus,by_ext,parents,cpu_chain,source_scopes=build_cpu(events)
    runtimes=collections.defaultdict(list)
    for i,e in enumerate(events):
        if e.get("ph")=="X" and e.get("cat") in RUNTIME_CATS and corr(e):runtimes[corr(e)].append(i)
    def owner_for_external(external,pid=None):
        candidates=by_ext.get(external,[])
        if pid is not None:
            scoped=[i for i in candidates if events[i].get("pid")==pid]
            if scoped:candidates=scoped
        return min(candidates,key=lambda i:events[i]["dur"]) if candidates else None
    cpu_threads=collections.defaultdict(list)
    for i,e in cpus:cpu_threads[(e.get("pid"),e.get("tid"))].append(i)
    cpu_thread_index={}
    for key,indices in cpu_threads.items():
        indices.sort(key=lambda i:(events[i]["ts"],-events[i]["dur"]))
        cpu_thread_index[key]=([events[i]["ts"] for i in indices],indices)
    def containing_cpu(runtime):
        a,b=interval(runtime);index=cpu_thread_index.get((runtime.get("pid"),runtime.get("tid")))
        if index is None:return None
        position=bisect.bisect_right(index[0],a)-1
        if position<0:return None
        i=index[1][position]
        while i is not None:
            x,y=interval(events[i])
            if x<=a and y>=b:return i
            i=parents.get(i)
        return None
    records=[];nodes=collections.defaultdict(set);coverage=collections.Counter()
    for i,gpu in enumerate(events):
        if gpu.get("ph")!="X" or gpu.get("cat") not in GPU_CATS or gpu.get("dur",0)<=0:continue
        rt_ids=runtimes.get(corr(gpu),[]) if corr(gpu) else []
        # Match the latest corresponding host launch preceding this GPU event.
        rt_ids=[j for j in rt_ids if events[j]["ts"]<=gpu["ts"]+.001]
        launch=max(rt_ids,key=lambda j:events[j]["ts"]) if rt_ids else None
        launch_event=events[launch] if launch is not None else None
        owner=None;method=None
        if ext(gpu):
            owner=owner_for_external(ext(gpu),launch_event.get("pid") if launch_event else None)
            if owner is not None:method="gpu_external_id"
        if owner is None and launch_event is not None and ext(launch_event):
            owner=owner_for_external(ext(launch_event),launch_event.get("pid"))
            if owner is not None:method="cuda_correlation_to_runtime_external_id"
        # Runtime API nested on the exact same CPU thread is a fallback when
        # external-ID recording is absent. Never infer using GPU time overlap.
        if owner is None and launch_event is not None and "graphlaunch" not in launch_event.get("name","").lower():
            owner=containing_cpu(launch_event)
            if owner is not None:method="cuda_correlation_to_cpu_interval_ancestry"
        chain=cpu_chain(owner) if owner is not None else []
        stage,reason=semantic(events,chain,source_scopes,gpu,declared)
        key=graph_key(gpu)
        if stage and key:nodes[key].add(stage)
        opaque=key is not None or launch_event is not None and "graphlaunch" in launch_event.get("name","").lower()
        record={"event_index":i,"device":str(gpu.get("args",{}).get("device",gpu.get("pid"))),"name":gpu.get("name"),"ts":gpu["ts"],"dur":gpu["dur"],"stream":gpu.get("args",{}).get("stream",gpu.get("tid")),"stage":stage,"semantic_reason":reason,"join_method":method,"gpu_external_id":ext(gpu),"cuda_correlation":corr(gpu),"runtime_name":launch_event.get("name") if launch_event else None,"runtime_external_id":ext(launch_event) if launch_event else None,"cpu_external_id":ext(events[owner]) if owner is not None else None,"cpu_anchor":events[owner].get("name") if owner is not None else None,"cpu_ancestry": [events[j].get("name") for j in chain[:12]],"graph_key":key,"opaque_graph":opaque}
        records.append(record)
        if launch_event:coverage["gpu_with_runtime_correlation"]+=1
        if owner is not None:coverage["gpu_with_cpu_owner"]+=1
    # Exact graph node propagation within one trace is permitted only if no
    # conflicting anchor exists; graph IDs are NEVER matched across traces.
    for r in records:
        if not r["stage"] and r["graph_key"] and len(nodes.get(r["graph_key"],()))==1:
            r["stage"]=next(iter(nodes[r["graph_key"]]));r["semantic_reason"]="same_trace_exact_context_graph_node_anchor";r["join_method"]="same_trace_graph_node"
        if not r["stage"]:r["stage"]="opaque_graph" if r["opaque_graph"] else "unattributed"
        coverage[r["join_method"] or "no_cpu_join"]+=1
    by_device=collections.defaultdict(list)
    for r in records:by_device[r["device"]].append(r)
    devices=[]
    for device,rows in by_device.items():
        grouped=collections.defaultdict(list);hypotheses=collections.defaultdict(list)
        for r in rows:
            grouped[r["stage"]].append(r)
            if r["stage"] in {"opaque_graph","unattributed"}:
                kind=collective_kind(r["name"] or "")
                if kind:hypotheses["name_only_"+kind].append(r)
                elif "moedynamic" in (r["name"] or "").lower():hypotheses["name_only_moe"].append(r)
                elif "sourcequant" in (r["name"] or "").lower():hypotheses["name_only_source_quant"].append(r)
        stages={}
        for name,items in grouped.items():
            stages[name]={**summary([r["dur"] for r in items]),"union_us":length((r["ts"],r["ts"]+r["dur"]) for r in items),"evidence":items[:example_limit],"cpu_invocations":len({r["cpu_external_id"] for r in items if r["cpu_external_id"] is not None})}
        intervals=[(r["ts"],r["ts"]+r["dur"]) for r in rows]
        confirmed=[r for r in rows if r["stage"] not in {"opaque_graph","unattributed"}]
        devices.append({"device":device,"gpu_events":len(rows),"gpu_sum_us":sum(r["dur"] for r in rows),"gpu_union_us":length(intervals),"gpu_envelope_us":max(b for a,b in intervals)-min(a for a,b in intervals),"strict_attributed_event_fraction":len(confirmed)/len(rows),"strict_attributed_summed_duration_fraction":sum(r["dur"] for r in confirmed)/sum(r["dur"] for r in rows),"stages":stages,"name_only_hypotheses_NOT_attribution":{k:summary([r["dur"] for r in v]) for k,v in hypotheses.items()}})
    cpu_counts=collections.Counter(e.get("name") for _,e in cpus if e.get("name")==SOURCE_OP or e.get("name") in MOE_OPS or "moe_forward" in e.get("name","").lower())
    return {"cpu_semantic_anchors":dict(cpu_counts),"join_coverage":dict(coverage),"devices":devices,"declared_activation_transport":declared,"graph_node_conflicts":sum(len(v)>1 for v in nodes.values())},records

def analyze(path,declared,example_limit):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt") as handle:payload=json.load(handle)
    if isinstance(payload,dict) and "traceEvents" not in payload:raise ValueError("Expected raw Torch traceEvents, not aggregated analysis: "+str(path))
    report,records=analyze_payload(payload,declared=declared,example_limit=example_limit)
    report.update(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),file_bytes=path.stat().st_size)
    return report,records

def compare(baselines,candidates):
    # Event totals depend on profile window length. Per strict CPU invocation
    # is emitted beside totals; comparable workload is a user-declared gate.
    rows=[]
    for label,traces in (("baseline",baselines),("candidate",candidates)):
        for trace in traces:
            for device in trace["devices"]:
                rows.append({"set":label,"trace":trace["source"],"device":device["device"],"strict_duration_coverage":device["strict_attributed_summed_duration_fraction"],"source_quant_cpu_calls":trace["cpu_semantic_anchors"].get(SOURCE_OP,0),"stages":{k:{"count":v["count"],"sum_us":v["sum_us"],"median_us":v["median_us"],"per_cpu_invocation_us":v["sum_us"]/v["cpu_invocations"] if v["cpu_invocations"] else None} for k,v in device["stages"].items()}})
    return rows

def self_test():
    def cpu(n,ts,dur,e):return {"ph":"X","cat":"cpu_op","name":n,"ts":ts,"dur":dur,"pid":10,"tid":10,"args":{"External id":e}}
    def runtime(ts,e,c,name="cudaLaunchKernel"):return {"ph":"X","cat":"cuda_runtime","name":name,"ts":ts,"dur":1,"pid":10,"tid":10,"args":{"External id":e,"correlation":c}}
    def gpu(n,ts,e,c,graph=None):
        args={"device":0,"context":1,"stream":7,"correlation":c}
        if e is not None:args["External id"]=e
        if graph:args.update({"graph id":graph[0],"graph node id":graph[1]})
        return {"ph":"X","cat":"kernel","name":n,"ts":ts,"dur":2,"pid":0,"tid":7,"args":args}
    events=[cpu("vllm::moe_forward_shared",0,100,1),cpu(SOURCE_OP,2,5,2),cpu(MOE_OPS[0],20,5,3),runtime(3,2,11),runtime(12,1,12),runtime(21,3,13),runtime(40,1,14),gpu("generic",102,2,11),gpu("ncclDevKernel_AllGather",104,1,12),gpu("generic",106,None,13),gpu("ncclDevKernel_ReduceScatter_bf16",108,1,14),gpu("ncclDevKernel_AllGather",120,None,999,graph=(5,1))]
    report,records=analyze_payload({"traceEvents":events})
    assert [r["stage"] for r in records]==["source_quant","fp8_ag","b12x_moe","bf16_rs","opaque_graph"]
    assert records[-1]["cpu_anchor"] is None
    # Misleading GPU names cannot override an exact CPU semantic anchor.
    misleading=[cpu(SOURCE_OP,0,10,1),runtime(2,1,11),gpu("ncclAllGather",20,1,11)]
    assert analyze_payload({"traceEvents":misleading})[1][0]["stage"]=="source_quant"
    # A graph-only trace never manufactures source quant ownership from names.
    opaque=analyze_payload({"traceEvents":[gpu("SourceQuant",10,None,1,graph=(1,1))]})[1][0]
    assert opaque["stage"]=="opaque_graph"
    seeded=[cpu(SOURCE_OP,0,10,1),runtime(2,1,11),gpu("generic",20,1,11,graph=(7,8)),gpu("generic",30,None,99,graph=(7,8))]
    assert [r["stage"] for r in analyze_payload({"traceEvents":seeded})[1]]==["source_quant","source_quant"]
    conflict=[cpu(SOURCE_OP,0,10,1),cpu(MOE_OPS[0],20,10,2),runtime(2,1,11),runtime(22,2,12),gpu("generic",40,1,11,graph=(7,8)),gpu("generic",50,2,12,graph=(7,8)),gpu("generic",60,None,99,graph=(7,8))]
    assert analyze_payload({"traceEvents":conflict})[1][-1]["stage"]=="opaque_graph"
    assert length([(0,4),(2,6)])==6 and overlap([(0,4)],[(2,6)])==2
    print(json.dumps({"status":"correlated_trace_cpu_self_test_passed","tests":["direct_external_id","runtime_correlation","cpu_ancestry","FP8_AG_scope","BF16_RS_scope","opaque_graph_no_guess","misleading_kernel_name","same_trace_graph_node_seed","conflicting_graph_node_not_propagated","interval_union"]}))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",nargs="*",type=Path,default=[])
    p.add_argument("--candidate",nargs="*",type=Path,default=[])
    p.add_argument("--declared-baseline-transport",choices=("auto","bf16","fp8"),default="auto")
    p.add_argument("--declared-candidate-transport",choices=("auto","bf16","fp8"),default="auto")
    p.add_argument("--phase",default="unknown",help="Declared profile phase; never guessed from kernels")
    p.add_argument("--output",type=Path)
    p.add_argument("--emit-kernels",type=Path,help="Optional detailed JSONL with IDs and ancestry")
    p.add_argument("--example-limit",type=int,default=5)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:self_test()
    if not a.baseline and not a.candidate:
        if a.self_test:return
        p.error("Provide raw baseline and/or candidate traces")
    if a.output is None:p.error("New --output path required")
    if a.output.exists() or a.emit_kernels and a.emit_kernels.exists():p.error("Preserve old evidence: output paths must be new")
    baseline=[];candidate=[]
    evidence=a.emit_kernels.open("x") if a.emit_kernels else None
    try:
        for label,paths,declared,target in (("baseline",a.baseline,a.declared_baseline_transport,baseline),("candidate",a.candidate,a.declared_candidate_transport,candidate)):
            for path in paths:
                result,records=analyze(path.resolve(),declared,a.example_limit);target.append(result)
                if evidence:
                    for record in records:evidence.write(json.dumps({"set":label,"trace":str(path),**record})+"\n")
    finally:
        if evidence:evidence.close()
    output={"schema":1,"status":"cpu_correlated_analysis_complete","phase_declared":a.phase,"gpu_work_executed":False,"baseline":baseline,"candidate":candidate,"comparison":compare(baseline,candidate),"limitations":["Ownership requires external-ID/correlation plus CPU ancestry; GPU names only refine collective kind after MoE ownership is proven.","Opaque graph launches cannot recover missing node CPU attribution. Name-only hypotheses are separate and must not be quoted as strict attribution.","Graph context/node identity is propagated only within the same trace; cross-process or cross-trace graph ID matching is forbidden.","AG tensor dtype is inferred only from a source-quant op inside the exact MoE call or explicit declared run contract; raw traces may not contain operand byte counts.","Summed GPU durations and interval unions are distinct. Neither is a full model critical path or accepted throughput score.","Compare identical workload/phase/window policy; normalization per CPU invocation does not repair mismatched workloads."]}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:json.dump(output,f,indent=2);f.write("\n")
    print(json.dumps({"output":str(a.output),"traces":[{"source":r["source"],"anchors":r["cpu_semantic_anchors"],"devices":[{"device":d["device"],"coverage":d["strict_attributed_summed_duration_fraction"],"stages":{k:round(v["sum_us"],3) for k,v in d["stages"].items()}} for d in r["devices"]]} for r in baseline+candidate]}))
if __name__=="__main__":main()
