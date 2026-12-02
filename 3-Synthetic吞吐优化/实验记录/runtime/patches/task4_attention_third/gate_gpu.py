"""Inactive same-process reference/candidate GPU gate. Default mode is CPU plan."""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, statistics, subprocess, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
TASK4=ROOT.parents[2]
torch=None

def case_plan(rows=(64,129,1024,4288)):
    cases=[]
    for mode in ("c4_fulltile","c128_masked"):
        for n in rows:
            if n<4:raise ValueError("At least four query rows for two histories")
            cases.append(dict(id=f"{mode}-long-r{n}",mode=mode,rows=n,
                prefixes=[126976,258048],sink=True,empty_first=True,holes=True))
        cases.append(dict(id=f"{mode}-boundaries",mode=mode,rows=65,
            prefixes=[123,255],sink=True,empty_first=True,holes=False))
        cases.append(dict(id=f"{mode}-no-sink",mode=mode,rows=65,
            prefixes=[0,127],sink=False,empty_first=True,holes=False))
    for c in cases:
        c["lengths"]=[c["rows"]//2,c["rows"]-c["rows"]//2]
        c["ratio"]=4 if c["mode"]=="c4_fulltile" else 128
        c["extra_page"]=64 if c["ratio"]==4 else 2
        c["extra_width"]=512 if c["ratio"]==4 else math.ceil(
            max((p+n)//128 for p,n in zip(c["prefixes"],c["lengths"]))/64)*64
        c["extra_width"]=max(64,c["extra_width"])
    return cases

def logical_rows(c):
    result=[]
    for owner,(n,prefix) in enumerate(zip(c["lengths"],c["prefixes"])):
        for i in range(n):
            row=len(result);pos=prefix+i
            start=max(0,pos-127);sw=list(range(start,pos+1))
            available=(pos+1)//c["ratio"]
            if c["ratio"]==4:
                # Deterministic unique subset, no equality of sparse sets assumed.
                take=min(512,available)
                step=61
                while available>0 and math.gcd(step,available)!=1:step+=2
                extra=[(j*step+i*17)%available for j in range(take)] if available else []
            else:extra=list(range(available))
            if c["empty_first"] and row==0:sw=[];extra=[]
            if c["holes"] and row==c["rows"]-1 and extra:
                extra=[-1 if j%17==0 else x for j,x in enumerate(extra)]
            result.append(dict(owner=owner,position=pos,main=sw,extra=extra))
    return result

def plan_output(cases):
    return dict(status="prepared_not_executed",GPU_launched=False,cases=cases,
        rows_contract="two disjoint histories; same raw inputs for both modules",
        modes=["C4 no lengths => FullTile","C128 explicit lengths => masked MG dual"],
        correctness="exact output and LSE bytes, guard rows, empty rows, history isolation, changed graph inputs",
        timing="alternating AB/BA CUDA-event samples; eager and CUDA graph; compile/warmup excluded",
        activation="none; raw module handles used without runtime monkeypatching")

def ensure_gpu_free():
    physical=os.environ.get("CUDA_VISIBLE_DEVICES","")
    if physical not in ("4","5","6","7"):
        raise RuntimeError("Use exactly one allowed physical GPU: CUDA_VISIBLE_DEVICES=4 (or 5/6/7)")
    p=subprocess.run(["nvidia-smi","-i",physical,"--query-compute-apps=pid",
        "--format=csv,noheader,nounits"],capture_output=True,text=True,check=True)
    pids=[s.strip() for s in p.stdout.splitlines() if s.strip().isdigit()]
    if pids:raise RuntimeError("Selected GPU occupied; no service is signalled: "+",".join(pids))
    return physical

def set_task4_caches():
    cache=TASK4/"runtime/cache/attention-third-gate"
    envs={"FLASHINFER_WORKSPACE_BASE":str(cache/"flashinfer"),"TMPDIR":str(cache/"tmp"),
        "XDG_CACHE_HOME":str(cache/"xdg"),"TORCH_EXTENSIONS_DIR":str(cache/"torch"),
        "TRITON_CACHE_DIR":str(cache/"triton"),"CUDA_CACHE_PATH":str(cache/"cuda"),
        "FLASHINFER_CUDA_ARCH_LIST":"12.0a","FLASHINFER_NVCC_THREADS":"1","MAX_JOBS":"2",
        "PYTHONDONTWRITEBYTECODE":"1","TASK4_RUNTIME":"0"}
    for k,v in envs.items():os.environ[k]=v
    for k in ("FLASHINFER_WORKSPACE_BASE","TMPDIR","XDG_CACHE_HOME","TORCH_EXTENSIONS_DIR","TRITON_CACHE_DIR","CUDA_CACHE_PATH"):
        Path(envs[k]).mkdir(parents=True,exist_ok=True)
    return envs

def build_modules():
    from integration import verify_sources,make_factory
    from flashinfer.jit.mla import gen_sparse_mla_sm120_module
    m=verify_sources()
    original=gen_sparse_mla_sm120_module()
    import importlib.util
    second=ROOT.parent/'task4_attention_second'
    second_spec=importlib.util.spec_from_file_location('frozen_second_integration',second/'integration.py')
    second_integration=importlib.util.module_from_spec(second_spec);second_spec.loader.exec_module(second_integration)
    second_manifest=second_integration.verify_sources()
    baseline=second_integration.make_factory(lambda:original,second_manifest)()
    candidate=make_factory(lambda:original,m)()
    assert baseline.name!=candidate.name
    assert str(baseline.get_library_path())!=str(candidate.get_library_path())
    changed=[(str(a),str(b)) for a,b in zip(baseline.sources,candidate.sources) if a!=b]
    assert len(changed)==1 and changed[0][1]==str(ROOT/"csrc/prefill_dispatch.cu")
    start=time.monotonic();ref=baseline.build_and_load();ref_s=time.monotonic()-start
    start=time.monotonic();new=candidate.build_and_load();new_s=time.monotonic()-start
    info=dict(reference_name=baseline.name,candidate_name=candidate.name,
        reference_library=str(baseline.get_library_path()),candidate_library=str(candidate.get_library_path()),
        changed_sources=changed,reference_build_load_s=ref_s,candidate_build_load_s=new_s,
        upstream_sha256=m["upstream_sha256"],candidate_sha256=m["candidate_sha256"])
    info["reference_candidate_sha256"]=second_manifest["candidate_sha256"]
    info["reference_manifest_sha256"]=m["comparison_reference_manifest_sha256"]
    return ref,new,info

def pack_cache(pages,page,seed):
    # FlashMLA DSV4 footer ABI: page*576 data, then page*8 scale bytes.
    # No model weights: deterministic synthetic cache values only.
    raw=torch.zeros((pages,page*584),dtype=torch.uint8,device="cuda")
    gen=torch.Generator(device="cuda").manual_seed(seed)
    for first in range(0,pages, max(1,4096//page)):
        count=min(max(1,4096//page),pages-first)
        x=torch.randn(count,page,512,generator=gen,device="cuda",dtype=torch.float32)*.3
        nope=x[...,:448].reshape(count,page,7,64)
        exponent=torch.ceil(torch.log2(nope.abs().amax(-1).clamp_min(1e-10)/448.))
        scale=torch.pow(2.,exponent)
        fp8=(nope/scale[...,None]).clamp(-448,448).to(torch.float8_e4m3fn)
        data=raw[first:first+count,:page*576].view(count,page,576)
        data[...,:448]=fp8.reshape(count,page,448).view(torch.uint8)
        data[...,448:]=x[...,448:].to(torch.bfloat16).contiguous().view(torch.uint8)
        raw[first:first+count,page*576:].view(count,page,8)[...,:7]=(exponent+127).to(torch.uint8)
    return raw.view(pages,page,584)

def make_data(c):
    logical=logical_rows(c);rng=random.Random(731+c["rows"]+c["ratio"])
    tables={"main":[],"extra":[]}; totals={"main":0,"extra":0}
    for owner,(n,prefix) in enumerate(zip(c["lengths"],c["prefixes"])):
        for kind,page,capacity in [("main",256,prefix+n),("extra",c["extra_page"],max(1,(prefix+n)//c["ratio"]))]:
            count=math.ceil(capacity/page);perm=list(range(count));rng.shuffle(perm)
            tables[kind].append([totals[kind]+x for x in perm]);totals[kind]+=count
    def physical(owner,position,kind,page):
        if position<0:return -1
        return tables[kind][owner][position//page]*page+position%page
    mi=[];ei=[];ml=[];el=[]
    for row in logical:
        owner=row["owner"]
        m=[physical(owner,x,"main",256) for x in row["main"]]
        e=[physical(owner,x,"extra",c["extra_page"]) for x in row["extra"]]
        ml.append(len(m));el.append(len(e))
        # FullTile has no lengths: -1 carries validity. Masked tails contain
        # positive stale in-range indices, checking lengths actually suppress reads.
        poison=-1 if c["mode"]=="c4_fulltile" else tables["main"][owner][0]*256
        ep=-1 if c["mode"]=="c4_fulltile" else tables["extra"][owner][0]*c["extra_page"]
        mi.append(m+[poison]*(128-len(m)));ei.append(e+[ep]*(c["extra_width"]-len(e)))
    device="cuda";n=c["rows"]
    main=pack_cache(totals["main"],256,731)
    extra=pack_cache(totals["extra"],c["extra_page"],128731)
    q=torch.randn(n,64,512,device=device,dtype=torch.bfloat16)*.3
    idx=torch.tensor(mi,device=device,dtype=torch.int32)
    exidx=torch.tensor(ei,device=device,dtype=torch.int32)
    mlen=torch.tensor(ml,device=device,dtype=torch.int32) if c["mode"]=="c128_masked" else None
    elen=torch.tensor(el,device=device,dtype=torch.int32) if c["mode"]=="c128_masked" else None
    sink=torch.linspace(-2.,3.,64,device=device,dtype=torch.float32) if c["sink"] else None
    stores=[torch.full((n+4,64,512),-99.,device=device,dtype=torch.bfloat16) for _ in range(2)]
    lstores=[torch.full((n+4,64),-77.,device=device,dtype=torch.float32) for _ in range(2)]
    return dict(q=q,main=main,extra=extra,idx=idx,exidx=exidx,mlen=mlen,elen=elen,sink=sink,
        stores=stores,lstores=lstores,outputs=[x[2:n+2] for x in stores],
        lses=[x[2:n+2] for x in lstores],owners=[x["owner"] for x in logical],
        original_lengths=[ml,el],logical=logical,tables=tables)

def run_raw(module,d,index):
    # Installed typed C++ binding; force MG_DUAL (3) and model DSV4 (1).
    # This avoids policy selecting decode at 64 rows and keeps independent raw handles.
    module.sparse_mla_sm120_paged_attention(d["q"],d["main"],d["idx"],d["outputs"][index],
        d["lses"][index],512**-.5,1,3,d["mlen"],d["sink"],d["extra"],d["exidx"],d["elen"],False)

def exact_check(d,label):
    a,b=d["outputs"];la,lb=d["lses"]
    output=bool(torch.equal(a.view(torch.uint8),b.view(torch.uint8)))
    lse=bool(torch.equal(la.view(torch.uint8),lb.view(torch.uint8)))
    guards=all(bool((x[:2]==-99).all() and (x[-2:]==-99).all()) for x in d["stores"])
    guards &= all(bool((x[:2]==-77).all() and (x[-2:]==-77).all()) for x in d["lstores"])
    finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    lse_valid=bool((~torch.isnan(la)).all() and (~torch.isnan(lb)).all())
    empty_zero=bool((a[0]==0).all() and (b[0]==0).all())
    return dict(stage=label,output_bytes_equal=output,lse_bytes_equal=lse,guards=guards,
        finite_output=finite,lse_has_no_nan=lse_valid,first_empty_row_zero=empty_zero,
        max_abs=float((a.float()-b.float()).abs().max()),
        passed=output and lse and guards and finite and lse_valid and empty_zero)

def alternate_timing(functions,repeats,iters):
    samples=[]
    for rep in range(repeats):
        order=[0,1] if rep%2==0 else [1,0];ms={}
        for i in order:
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):functions[i]()
            end.record();end.synchronize()
            ms["reference" if i==0 else "candidate"]=start.elapsed_time(end)/iters
        samples.append(dict(order=["reference" if i==0 else "candidate" for i in order],ms=ms))
    med={k:statistics.median(s["ms"][k] for s in samples) for k in ("reference","candidate")}
    return dict(samples=samples,median_ms=med,speedup=med["reference"]/med["candidate"],
        contract="isolated kernel CUDA-event timing; not official benchmark throughput")

def profile_selection(functions,mode,output):
    acts=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]
    names=[]
    for label,fn in zip(("reference","candidate"),functions):
        with torch.profiler.profile(activities=acts) as prof:
            fn();torch.cuda.synchronize()
        found=sorted({e.name for e in prof.events() if "sparse_mla_prefill_mg_dual" in e.name})
        expected="fulltile_kernel" if mode=="c4_fulltile" else "dual_kernel"
        assert any(expected in name for name in found),(mode,label,found)
        path=output.with_name(output.stem+"-"+mode+"-"+label+".trace.json")
        prof.export_chrome_trace(str(path));names.append(dict(module=label,kernels=found,trace=str(path)))
    return names

def one_case(c,modules,repeats,iters,profile,output):
    d=make_data(c)
    fns=[lambda m=m,i=i:run_raw(m,d,i) for i,m in enumerate(modules)]
    for _ in range(3):
        for fn in fns:fn()
    torch.cuda.synchronize()
    rec=dict(case=c,checks=[exact_check(d,"eager")],
        inputs_shared_between_modules=True,
        cache_bytes=int(d["main"].numel()+d["extra"].numel()),
        eager_timing=alternate_timing(fns,repeats,iters))
    if profile:rec["kernel_selection"]=profile_selection(fns,c["mode"],output)
    # Change only request 0 Q: independent history 1 output must not change.
    before=[x[c["lengths"][0]:].clone() for x in d["outputs"]]
    d["q"][:c["lengths"][0]].mul_(.875)
    for fn in fns:fn()
    torch.cuda.synchronize()
    rec["checks"].append(exact_check(d,"history0_q_changed"))
    rec["history1_unchanged"]=all(torch.equal(x[c["lengths"][0]:],b) for x,b in zip(d["outputs"],before))
    # Replace only history 0 cache pages with another valid packed FP8 cache.
    # This checks actual KV ownership, not just query-row independence.
    frozen=[x[c["lengths"][0]:].clone() for x in d["outputs"]]
    for key,page in (("main",256),("extra",c["extra_page"])):
        count=len(d["tables"][key][0])
        d[key][:count].copy_(pack_cache(count,page,8181+page))
    for fn in fns:fn()
    torch.cuda.synchronize()
    rec["checks"].append(exact_check(d,"history0_KV_replaced"))
    rec["history1_KV_isolation"]=all(torch.equal(x[c["lengths"][0]:],b) for x,b in zip(d["outputs"],frozen))
    graphs=[]
    for fn in fns:
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):fn()
        graphs.append(graph)
    for phase in range(3):
        d["q"].copy_(torch.randn_like(d["q"])*(.25+.05*phase))
        # Mutate valid physical indices inside each history without changing shapes.
        for row in (1,c["rows"]-1):
            d["idx"][row,:min(8,d["original_lengths"][0][row])]=d["idx"][row,:min(8,d["original_lengths"][0][row])].flip(0)
        if d["mlen"] is not None:
            d["mlen"][1]=max(0,d["original_lengths"][0][1]-(phase+1))
            d["elen"][1]=max(0,d["original_lengths"][1][1]-(phase+1))
        # Fresh eager reference plus both captured graphs on changed inputs.
        fns[0]();eager_out=d["outputs"][0].clone();eager_lse=d["lses"][0].clone()
        for g in graphs:g.replay()
        torch.cuda.synchronize()
        check=exact_check(d,f"graph_replay_changed_inputs_{phase}")
        check["reference_graph_vs_fresh_eager"]=bool(torch.equal(eager_out,d["outputs"][0]) and
            torch.equal(eager_lse.view(torch.uint8),d["lses"][0].view(torch.uint8)))
        check["passed"] &= check["reference_graph_vs_fresh_eager"]
        rec["checks"].append(check)
    rec["graph_timing"]=alternate_timing([g.replay for g in graphs],repeats,iters)
    rec["passed"]=all(x["passed"] for x in rec["checks"]) and rec["history1_unchanged"] and rec["history1_KV_isolation"]
    return rec

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute",action="store_true")
    ap.add_argument("--rows",default="64,129,1024,4288")
    ap.add_argument("--repeats",type=int,default=8)
    ap.add_argument("--iters",type=int,default=5)
    ap.add_argument("--output")
    args=ap.parse_args(argv)
    cases=case_plan(tuple(map(int,args.rows.split(","))))
    if not args.execute:
        print(json.dumps(plan_output(cases),indent=2));return 0
    if not args.output:raise ValueError("--output required with --execute")
    if args.repeats<4 or args.iters<1:raise ValueError("At least 4 alternating samples required")
    output=Path(args.output).resolve()
    if not output.is_relative_to(TASK4/"results"):raise ValueError("Evidence must be under task4/results")
    if output.exists():raise FileExistsError("Refusing to overwrite evidence: "+str(output))
    physical=ensure_gpu_free() # Before any CUDA/PyTorch import.
    cache_env=set_task4_caches()
    global torch
    import torch
    if torch.cuda.get_device_capability()!=(12,0):raise RuntimeError("This gate is compiled for exact SM120 (12,0)")
    torch.manual_seed(73119);torch.cuda.manual_seed_all(73119)
    output.parent.mkdir(parents=True,exist_ok=True)
    result=dict(schema=1,candidate="task4_attention_third",created_epoch_s=time.time(),
        physical_gpu=physical,GPU_launched=False,status="building",passed=False,
        cache_environment=cache_env,cases=[])
    def save():output.write_text(json.dumps(result,indent=2)+"\n")
    save()
    try:
        ref,new,info=build_modules();result["modules"]=info;result["status"]="running";save()
        seen=set()
        for c in cases:
            result["GPU_launched"]=True
            rec=one_case(c,(ref,new),args.repeats,args.iters,c["mode"] not in seen,output)
            seen.add(c["mode"]);result["cases"].append(rec);save()
            print(json.dumps(dict(case=c["id"],passed=rec["passed"],
                eager=rec["eager_timing"]["median_ms"],graph=rec["graph_timing"]["median_ms"])),flush=True)
            if not rec["passed"]:raise RuntimeError("Numerical/graph/history contract failed: "+c["id"])
        result["passed"]=True;result["status"]="GPU_gate_passed"
    except Exception as e:
        result["status"]="failed";result["error_type"]=type(e).__name__;result["error"]=str(e)
        raise
    finally:save()
    return 0
if __name__=="__main__":raise SystemExit(main())
