"""Explicit child execution of original decorated mapped/prequant full frontends."""
from __future__ import annotations
import argparse, copy, gc, hashlib, importlib, inspect, json, math, os, pathlib, sys, traceback, types
import contract as c

ACTIVE_CASE = {}
RUNTIME_CALLS = []
COMPILES = []

def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--origin", choices=c.ORIGINS, required=True)
    parser.add_argument("--arm", choices=("current", "next"), required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--parent-pid", type=int, required=True)
    return parser.parse_args()

def child_preflight(args):
    if not args.execute or os.environ.get("CUDA_VISIBLE_DEVICES") != "4":
        raise RuntimeError("Child requires explicit execute and physicalGPU4 only")
    if os.getppid() != args.parent_pid or os.environ.get("TASK4_FC2_FRONTEND_PARENT") != str(args.parent_pid):
        raise RuntimeError("GPU child must be a direct fresh child of the gate parent")
    c.require_execution_environment()
    if c.sha(c.SOURCE_MANIFEST) != args.source_sha:
        raise RuntimeError("Parent/child source manifest differs")
    c.validate_source_manifest()
    output = args.output.resolve()
    if not output.is_relative_to(c.ROOT/"results") or not output.is_dir() or (output/"summary.json").exists():
        raise RuntimeError("Child output must be a new parent-owned result directory")
    return output

def launcher_record(module):
    cls = module._DynamicMoEW4A8Launch
    function = inspect.unwrap(cls.__call__)
    code = getattr(function, "_original_code", function.__code__)
    path = pathlib.Path(module.__file__).resolve()
    if pathlib.Path(code.co_filename).resolve() != path:
        raise RuntimeError("Decorated launcher code origin differs")
    return dict(module=cls.__module__, name=cls.__name__, path=str(path), sha256=c.sha(path),
                code_filename=code.co_filename, signature=str(inspect.signature(cls.__call__)),
                genuinely_decorated=hasattr(cls.__call__, "__wrapped__") or hasattr(function, "_original_code"))

def install_compile_probe(module):
    previous = module.b12x_compile
    class RuntimeProxy:
        def __init__(self, compiled, meta):
            self.compiled, self.meta = compiled, meta
        def __getattr__(self, name):
            return getattr(self.compiled, name)
        def __call__(self, *args, **kwargs):
            result = self.compiled(*args, **kwargs)
            # Completed Python launch submission is distinct from actual CUDA activity.
            RUNTIME_CALLS.append(dict(self.meta, case=copy.deepcopy(ACTIVE_CASE)))
            return result
    def compile_probe(func, *args, **kwargs):
        backend = getattr(func, "_kernel", None)
        phase2 = getattr(backend, "materialized_phase2_kernel", None)
        spec = kwargs.get("compile_spec")
        meta = dict(origin=type(func).__module__+"."+type(func).__name__,
                    source_m=getattr(phase2, "source_tile_m", None),
                    external_fc1=bool(getattr(backend, "external_materialized_fc1", False)),
                    external_fc2=bool(getattr(backend, "external_materialized_fc2", False)),
                    repacked=bool(getattr(backend, "w4a8_repacked", False)),
                    phase2_factory=type(phase2).__module__+"."+type(phase2).__name__)
        compiled = previous(func, *args, **kwargs)
        # The current loader can replace an inert/unsupported candidate with Parent.
        phase2 = getattr(backend, "materialized_phase2_kernel", None)
        meta["phase2_factory_after_compile"] = type(phase2).__module__+"."+type(phase2).__name__
        meta["incoming_compile_key"] = repr(getattr(spec, "json_key", None))
        COMPILES.append(meta)
        return RuntimeProxy(compiled, meta)
    module.b12x_compile = compile_probe

def tensor_hash(torch, tensor):
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()

def guarded(torch, shape, dtype, device, tag):
    count = math.prod(shape)
    itemsize = torch.empty((), dtype=dtype).element_size()
    # Byte guards are a multiple of all vector alignments used by the ABI.
    guard_bytes = 256
    storage = torch.full((count*itemsize+2*guard_bytes,), tag, dtype=torch.uint8, device=device)
    view = storage[guard_bytes:-guard_bytes].view(dtype).reshape(shape)
    def check():
        if not bool((storage[:guard_bytes] == tag).all() and (storage[-guard_bytes:] == tag).all()):
            raise RuntimeError("Input/scratch/output guard bytes changed")
        return True
    return view, check, storage

def mutate(torch, buffers, case, generation=0):
    x, ids, routes, mapping = (buffers[name] for name in ("x", "ids", "routes", "mapping"))
    rows = x.shape[0]
    # Every paired arm derives identical concrete inputs independently.
    generator = torch.Generator(device="cpu").manual_seed(41031+rows*7+ids.element_size()*13+generation*101)
    host_x = torch.randn((rows, c.GEOMETRY["H"]), generator=generator, dtype=torch.float32)*.25
    host_ids = torch.randint(0, 256, (rows, 6), generator=generator, dtype=torch.int64)
    host_routes = torch.rand((rows, 6), generator=generator, dtype=torch.float32)
    host_routes /= host_routes.sum(-1, keepdim=True)
    mapping_values, owned_values = c.ownership_map(case["ownership"], generation)
    host_map = torch.tensor(mapping_values, dtype=torch.int32)
    owned = torch.tensor(owned_values, dtype=torch.int64)
    if case["case"] == "nonlocal_only":
        remote = torch.nonzero(host_map < 0).flatten()
        host_ids = remote[torch.arange(rows*6).reshape(rows, 6)%remote.numel()]
    elif case["case"] == "invalid_global":
        host_ids[:, ::2] = -1
        host_ids[:, 1::2] = 261
    elif case["case"] == "skew_one":
        host_ids.fill_(int(owned[0]))
    elif case["case"] == "ragged_expert_tail":
        # Hot expert exceeds one source tile; remaining routes create partial tails.
        host_ids = owned[(torch.arange(rows*6).reshape(rows, 6)*7//19)%64]
        host_ids[:max(1, rows//3), :3] = owned[0]
        host_ids[-1, 1::2] = -1
    elif case["case"] == "zero_input":
        host_x.zero_()
    elif case["case"] == "zero_route":
        host_routes.zero_()
    x.copy_(host_x.to(dtype=torch.bfloat16))
    ids.copy_(host_ids.to(dtype=ids.dtype))
    routes.copy_(host_routes)
    mapping.copy_(host_map)
    if buffers.get("payload") is not None:
        q, s = buffers["quantize"](x)
        buffers["payload"].copy_(q)
        buffers["scales"].copy_(s)

def compare(torch, reference, actual):
    x, y = reference.float(), actual.float()
    zero = not torch.count_nonzero(x).item() and not torch.count_nonzero(y).item()
    result = dict(relative_l2=float((x-y).norm()/x.norm().clamp_min(1e-8)),
                  cosine=1.0 if zero else float(torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0)),
                  finite=bool(torch.isfinite(x).all() and torch.isfinite(y).all()))
    if not result["finite"] or result["relative_l2"] > .03 or result["cosine"] < .999:
        raise RuntimeError("Unchanged full-frontend tolerances failed: "+str(result))
    return result

def run(args):
    output = child_preflight(args)
    patches = c.ROOT/"runtime/patches"
    sys.path[:0] = [str(patches), str(patches/"b12x_research"),
        str(patches/"b12x_research/fusion_research"), str(patches/"b12x_research/planner_research"),
        str(patches/"agrs_fp8_research")]
    import torch
    from b12x.moe import fused_moe
    from ownership_planner import make_caps
    import fusion_entry, task3_fusion_impl, task3_fp8_impl, source_quant
    # Fully import both originals before process-local identity replacement.
    from packed_fp8_transport_research.fused import packet_impl
    from moe_fp8_packet_regquant_20261114 import packet_impl as regquant_impl
    fusion_entry.verify_sources()
    fp8_entry = importlib.import_module("agrs_fp8_research.entry")
    fp8_entry.verify_sources()
    source = c.validate_source_manifest()
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    context_probe=torch.empty(1,device=device);torch.cuda.synchronize()
    expected_gpu=os.environ.get("TASK4_FC2_EXPECTED_GPU4_UUID")
    reported_uuid=getattr(torch.cuda.get_device_properties(0),"uuid",None)
    compute_rows=None
    if reported_uuid is None:
        import subprocess
        compute_rows=[]
        text=subprocess.check_output(["nvidia-smi","-i","4,5,6,7","--query-compute-apps=pid,gpu_uuid","--format=csv,noheader"],text=True)
        for line in text.splitlines():
            if line.strip():
                pid,uuid=[part.strip() for part in line.split(",")]
                compute_rows.append((int(pid),uuid))
    c.require_gpu_uuid(expected_gpu,reported=reported_uuid,compute_rows=compute_rows,pid=os.getpid())
    gpu_identity=dict(physical_gpu4_uuid=expected_gpu,reported_context_uuid=None if reported_uuid is None else str(reported_uuid),compute_pid_uuid_rows=compute_rows)
    fake_worker = types.SimpleNamespace(model_runner=types.SimpleNamespace(model=None, cudagraph_manager=None))
    from materialized_fc1_regquant_20261115.integration import install_factory
    parent_fc1 = install_factory(fake_worker)
    frozen = c.read(c.ROOT/"configs/candidate-qnorm-fc2coverage-20261121T151905Z-eaa79d698447.json")
    env = frozen["environment"]
    for key in ("TASK4_FC1_SCHEDULE_VARIANT", "TASK4_FC1_SCHEDULE_GATE", "TASK4_FC2_METADATA_GATE"):
        os.environ[key] = env[key]
    os.environ.update(TASK4_FC2_METADATA="1", TASK4_FC2_SERVING_NEXT="1",
                      TASK4_LAUNCH_GENERATION="isolated-full-frontend-"+args.origin+"-"+args.arm)
    from task4_fc1_schedule import integration as fc1
    fc1_state = fc1.install(fake_worker)
    fc2 = importlib.import_module("task4_fc2_serving_next.integration" if args.arm == "next"
                                 else "task4_fc2_serving.integration")
    fc2_state = fc2.install(fake_worker)
    module = task3_fusion_impl if args.origin == "mapped_bf16" else task3_fp8_impl
    provenance = launcher_record(module)
    if provenance["module"] != c.MODULES[args.origin] or not provenance["genuinely_decorated"]:
        raise RuntimeError("Must use genuine original decorated full launcher")
    expected = c.read(patches/"task4_fc2_serving_next/manifest.json")["launchers"][
        c.MODULES[args.origin]+"._DynamicMoEW4A8Launch"]
    if provenance["path"] != expected["path"] or provenance["sha256"] != expected["sha256"]:
        raise RuntimeError("Full decorated launcher provenance differs")
    install_compile_probe(module)
    source_quant.warmup()
    E, L, H, I, K = 256, 64, 4096, 2048, 6
    generator = torch.Generator(device="cpu").manual_seed(491731)
    weight_owners, weight_checks, raw_weights = [], [], []
    for shape in ((L, 2*I, H//2), (L, H, I//2)):
        tensor, check, owner = guarded(torch, shape, torch.uint8, device, 0xE3)
        host = torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)
        magnitude = host & 0x77
        nonzero = (magnitude | magnitude >> 1 | magnitude >> 2) & 0x11
        host.bitwise_and_(0x77 | (nonzero << 3))
        tensor.copy_(host)
        raw_weights.append(tensor);weight_checks.append(check);weight_owners.append(owner)
    w1, w2 = raw_weights
    original_weight_hashes = [tensor_hash(torch, weight) for weight in raw_weights]
    constant_inputs = {}
    for name, shape, dtype, value in [
        ("ones", (L,), torch.float32, 1),
        ("w1_blockscale", (L,2*I,H//32), torch.uint8, 120),
        ("w2_blockscale", (L,H,I//32), torch.uint8, 120)]:
        tensor, check, owner = guarded(torch,shape,dtype,device,0xB3)
        tensor.fill_(value)
        constant_inputs[name]=tensor;weight_checks.append(check);weight_owners.append(owner)
    ones=constant_inputs["ones"]
    constant_hashes={name:tensor_hash(torch,tensor) for name,tensor in constant_inputs.items()}
    wp = fused_moe.plan_weights(quant_modes="w4a8_mx", source_format="fp4_e8m0_k32", activation="silu",
        params_dtype=torch.bfloat16, num_experts=L, hidden_size=H, intermediate_size=I, w13_layout="w31")
    prepared = fused_moe.prepare_weights(plan=wp, w1_fp4=w1, w2_fp4=w2,
        w1_blockscale=constant_inputs["w1_blockscale"],
        w2_blockscale=constant_inputs["w2_blockscale"],
        w1_global_scale=ones, w2_global_scale=ones, a1_gscale=ones, a2_gscale=ones,
        params_dtype=torch.bfloat16)
    (output/"outputs").mkdir()
    (output/"inputs").mkdir()
    cases, graph_results, stream_results, buffer_hashes,observations = [], [], [], [],[]
    def persist_observation(key,buffers,actual,analytic_zero=False):
        values={name:buffers[name].detach().cpu() for name in ("x","ids","routes","mapping","payload","scales") if name in buffers}
        basename=key.replace("|","--")+".pt"
        input_file=output/"inputs"/basename
        torch.save(values,input_file)
        target=output/"outputs"/basename
        torch.save(actual.detach().cpu(),target)
        if not bool(torch.isfinite(actual).all()):raise RuntimeError("Nonfinite persisted output")
        if analytic_zero and torch.count_nonzero(actual).item():raise RuntimeError("Analytic changed-state zero failed")
        observations.append(dict(key=key,file="outputs/"+basename,output_sha256=c.sha(target),
            input_file="inputs/"+basename,input_file_sha256=c.sha(input_file),
            inputs={name:tensor_hash(torch,buffers[name]) for name in values},
            guards=True,inputs_unchanged=True,finite=True,analytic_zero=analytic_zero))
    def allocate(rows, id_bytes):
        buffers, checks, owners = {}, [], []
        definitions = dict(x=((rows,H),torch.bfloat16),ids=((rows,K),torch.int32 if id_bytes==4 else torch.int64),
            routes=((rows,K),torch.float32),mapping=((E,),torch.int32),out=((rows,H),torch.bfloat16))
        if args.origin == "prequant_fp8":
            definitions.update(payload=((rows,H),torch.uint8),scales=((rows,H//32),torch.uint8))
        for n,(shape,dtype) in definitions.items():
            buffers[n], check, owner = guarded(torch,shape,dtype,device,0xC7)
            checks.append(check);owners.append(owner)
        base = fused_moe.Caps(max_tokens=rows,num_topk=K,device=device,weight_plan=prepared.plan,
            core_token_counts=(rows,),route_num_experts=0,quant_mode="w4a8_mx",frozen=True,
            deterministic_output=False,swiglu_limit=10.0)
        caps, decision = make_caps(base,global_experts=E,strategy="ownership")
        expectation=c.native_expectation(rows)
        if decision.selected_tile_m!=expectation["planned_tile_m"]:
            raise RuntimeError("Actual ownership planner differs from pinned native expectation")
        plan = fused_moe.plan(caps)
        if plan.launch_plan.implementation != "dynamic":
            raise RuntimeError("Requested full frontend selected a non-dynamic plan")
        spec = plan.scratch_specs()[0]
        scratch,check,owner = guarded(torch,spec.shape,torch.uint8,device,0xD9)
        checks.append(check);owners.append(owner)
        binding=fused_moe.bind(plan,scratch=scratch,a=buffers["x"],experts=prepared,
            topk_weights=buffers["routes"],topk_ids=buffers["ids"],output=buffers["out"],
            input_scales_static=True)
        buffers.update(scratch=scratch,quantize=source_quant.quantize,owners=owners,checks=checks)
        if args.origin == "mapped_bf16":
            buffers["launch"]=lambda:fusion_entry.run(binding,buffers["mapping"])
        else:
            # Genuine run_prequant is called through its original complete wrapper.
            buffers["launch"]=lambda:fp8_entry.run_prequant(plan=plan,scratch=scratch,
                payload=buffers["payload"],scales=buffers["scales"],prepared=prepared,
                topk_weights=buffers["routes"],topk_ids=buffers["ids"],output=buffers["out"],
                expert_map=buffers["mapping"])
        buffers["decision"]=decision.to_dict()
        buffers["expectation"]=expectation
        return buffers
    def input_snapshots(buffers):
        return {n:buffers[n].clone() for n in ("x","ids","routes","mapping","payload","scales") if n in buffers}
    def check_buffers(buffers,before):
        for check in buffers["checks"]:check()
        for name,old in before.items():
            if not torch.equal(buffers[name],old):
                raise RuntimeError("Read-only full frontend input mutated: "+name)
    for rows in c.ROWS:
        for id_bytes in c.ID_BYTES:
            buffers=allocate(rows,id_bytes)
            random_case=dict(rows=rows,id_bytes=id_bytes,case="random",ownership="identity")
            mutate(torch,buffers,random_case)
            for _ in range(3):buffers["launch"]()
            torch.cuda.synchronize()
            for case in (row for row in c.case_matrix() if row["rows"]==rows and row["id_bytes"]==id_bytes):
                ACTIVE_CASE.clear();ACTIVE_CASE.update(case,stage="numeric")
                mutate(torch,buffers,case)
                buffers["scratch"].fill_(0xA5);buffers["out"].fill_(float("nan"))
                before=input_snapshots(buffers)
                initial_calls=len(RUNTIME_CALLS)
                buffers["launch"]();torch.cuda.synchronize()
                check_buffers(buffers,before)
                if not bool(torch.isfinite(buffers["out"]).all()):raise RuntimeError("Nonfinite full frontend output")
                exact_zero=None
                if case["case"] in c.EXACT_ZERO:
                    exact_zero=not bool(torch.count_nonzero(buffers["out"]).item())
                    if not exact_zero:raise RuntimeError("Analytic zero case was not exactly zero")
                actual_calls=RUNTIME_CALLS[initial_calls:]
                expected_external=buffers["expectation"]["external_fc2"]
                if not actual_calls or any(row["external_fc2"]!=expected_external for row in actual_calls):
                    raise RuntimeError("Observed native/external FC2 coverage differs from pinned planner")
                if expected_external and any(row["source_m"]!=buffers["expectation"]["planned_tile_m"] for row in actual_calls):
                    raise RuntimeError("Observed actual external sourceM differs")
                key=c.case_key(case)
                persist_observation("numeric|"+key,buffers,buffers["out"],case["case"] in c.EXACT_ZERO)
                cases.append(dict(case,finite=True,exact_zero=exact_zero,input_guards=True,scratch_guards=True,
                                  output_guards=True,inputs_unchanged=True,full_launch_submissions=len(actual_calls),
                                  coverage=buffers["expectation"]["coverage"],expected_external_fc2=expected_external))
            # Profile a real full call separately from numeric runs to prove CUDA phase2 launch.
            ACTIVE_CASE.clear();ACTIVE_CASE.update(random_case,stage="profiler")
            mutate(torch,buffers,random_case)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                buffers["launch"]();torch.cuda.synchronize()
            trace=output/("trace-m"+str(rows)+"-i"+str(id_bytes*8)+".json")
            prof.export_chrome_trace(str(trace))
            events=json.loads(trace.read_text()).get("traceEvents",[])
            phase2=[event for event in events if event.get("ph")=="X" and
                    ("kernel" in str(event.get("cat","")).lower()) and
                    ("phase2" in str(event.get("name","")).lower())]
            if buffers["expectation"]["external_fc2"] and not phase2:
                raise RuntimeError("No actual CUDA phase2 events recorded for dense FC2 case")
            if not buffers["expectation"]["external_fc2"] and phase2:
                raise RuntimeError("Native monolithic regression unexpectedly launched phase2")
            buffer_hashes.append(dict(rows=rows,id_bytes=id_bytes,
                initial_inputs={name:tensor_hash(torch,buffers[name]) for name in ("x","ids","routes","mapping")},
                phase2_cuda_events=len(phase2),phase2_kernel_names=sorted({event["name"] for event in phase2}),
                trace_sha256=c.sha(trace),decision=buffers["decision"]))
            # Capture complete original frontend; mutate all live operands without recapture.
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):buffers["launch"]()
            for state in c.GRAPH_STATES:
                case=dict(rows=rows,id_bytes=id_bytes,case=state["case"],ownership=state["ownership"])
                ACTIVE_CASE.clear();ACTIVE_CASE.update(case,stage="changed_graph",state=state["name"])
                mutate(torch,buffers,case,state["generation"])
                if state["poison"]:
                    buffers["scratch"].fill_(0xA5);buffers["out"].fill_(float("nan"))
                before=input_snapshots(buffers)
                graph.replay();torch.cuda.synchronize();captured=buffers["out"].clone()
                if state["poison"]:
                    buffers["scratch"].fill_(0x5A);buffers["out"].fill_(float("nan"))
                buffers["launch"]();torch.cuda.synchronize()
                result=compare(torch,buffers["out"],captured)
                check_buffers(buffers,before)
                prefix="m"+str(rows)+"-i"+str(id_bytes*8)
                persist_observation("graph|"+prefix+"-"+state["name"],buffers,captured,case["case"] in c.EXACT_ZERO)
                graph_results.append(dict(rows=rows,id_bytes=id_bytes,state=state,
                    changed_activations_routes_ids_and_ownership=True,guards=True,inputs_unchanged=True,**result))
            del graph
            # Two complete calls use private scratch/output/input/route/map storage.
            other=allocate(rows,id_bytes)
            stream_a,stream_b=torch.cuda.Stream(),torch.cuda.Stream()
            state_a,state_b=c.STREAM_STATES
            case_a=dict(rows=rows,id_bytes=id_bytes,case=state_a["case"],ownership=state_a["ownership"])
            case_b=dict(rows=rows,id_bytes=id_bytes,case=state_b["case"],ownership=state_b["ownership"])
            mutate(torch,buffers,case_a,state_a["generation"]);mutate(torch,other,case_b,state_b["generation"])
            buffers["launch"]();other["launch"]();torch.cuda.synchronize()
            expected_a,expected_b=buffers["out"].clone(),other["out"].clone()
            before_a,before_b=input_snapshots(buffers),input_snapshots(other)
            # Eager oracle remains in clones only. Poisoning is queued on the
            # default stream before start; each private stream waits for it.
            c.poison_stream_buffers(buffers,other)
            stream_cases=[dict(case_a,stage="private_stream",state=state_a["name"]),
                          dict(case_b,stage="private_stream",state=state_b["name"])]
            initial_stream_calls=len(RUNTIME_CALLS)
            start=torch.cuda.Event();start.record()
            with torch.cuda.stream(stream_a):
                ACTIVE_CASE.clear();ACTIVE_CASE.update(stream_cases[0])
                stream_a.wait_event(start);buffers["launch"]()
                done_a=torch.cuda.Event();done_a.record()
            with torch.cuda.stream(stream_b):
                ACTIVE_CASE.clear();ACTIVE_CASE.update(stream_cases[1])
                stream_b.wait_event(start);other["launch"]()
                done_b=torch.cuda.Event();done_b.record()
            torch.cuda.current_stream().wait_event(done_a);torch.cuda.current_stream().wait_event(done_b)
            torch.cuda.synchronize()
            c.validate_stream_submissions(RUNTIME_CALLS[initial_stream_calls:],args.origin,
                                          buffers["expectation"],stream_cases)
            pair_a,pair_b=compare(torch,expected_a,buffers["out"]),compare(torch,expected_b,other["out"])
            check_buffers(buffers,before_a);check_buffers(other,before_b)
            if buffers["scratch"].untyped_storage().data_ptr()==other["scratch"].untyped_storage().data_ptr():
                raise RuntimeError("Two streams unexpectedly share scratch")
            prefix="m"+str(rows)+"-i"+str(id_bytes*8)
            persist_observation("stream|"+prefix+"-"+state_a["name"],buffers,buffers["out"])
            persist_observation("stream|"+prefix+"-"+state_b["name"],other,other["out"])
            stream_results.append(dict(rows=rows,id_bytes=id_bytes,private_buffers=True,event_handoff=True,
                                       outputs_poisoned_before_handoff=True,scratch_poison_patterns=[0xA5,0x5A],
                                       completed_full_stream_submissions=2,guards=True,stream_a=pair_a,stream_b=pair_b))
            del other,buffers
            gc.collect()
            torch.cuda.empty_cache()
    if [tensor_hash(torch,w) for w in raw_weights] != original_weight_hashes:
        raise RuntimeError("Read-only weight bytes changed")
    if {name:tensor_hash(torch,tensor) for name,tensor in constant_inputs.items()} != constant_hashes:
        raise RuntimeError("Read-only scales/global inputs changed")
    for check in weight_checks:check()
    cache_root=pathlib.Path(os.environ["B12X_COMPILE_CACHE_DIR"]).resolve()
    if cache_root!=(output/"cache/b12x-compile").resolve():raise RuntimeError("Actual B12X cache root differs")
    manifests=[]
    for path in sorted(cache_root.rglob("*.json")):
        text=path.read_text(errors="replace")
        if "task4.fc1.schedule.frontend" in text or "task4.fc2.metadata" in text:
            manifests.append(dict(path=str(path.relative_to(output)),sha256=c.sha(path),
                has_retained_fc1="task4.fc1.schedule.frontend" in text,
                has_next_fc2="task4.fc2.metadata.coverage.frontend" in text,
                has_current_fc2="task4.fc2.metadata.frontend" in text))
    if not any(row["has_retained_fc1"] for row in manifests):raise RuntimeError("Retained FC1 compile closure not observed")
    if args.arm=="next" and not any(row["has_next_fc2"] for row in manifests):
        raise RuntimeError("Next FC2 compile closure not observed")
    live=[row for row in RUNTIME_CALLS if row["external_fc2"]]
    expected_origin=c.MODULES[args.origin]+"._DynamicMoEW4A8Launch"
    if not live or any(row["origin"]!=expected_origin for row in live):
        raise RuntimeError("Actual frontend origin evidence differs")
    if args.arm=="next" and any(not row["phase2_factory_after_compile"].startswith("task4_fc2_metadata.") for row in live):
        raise RuntimeError("Next arm did not execute candidate phase2 composition")
    if args.arm=="current" and any(row["phase2_factory_after_compile"].startswith("task4_fc2_metadata.") for row in live):
        raise RuntimeError("Current omitted-origin arm unexpectedly used next FC2")
    c.validate_observations(observations)
    summary=dict(status="arm_completed",GPU_used=True,origin=args.origin,arm=args.arm,geometry=c.GEOMETRY,
        source=source,launcher=provenance,weight_hashes=original_weight_hashes,weight_inputs_unchanged=True,
        cases=cases,graphs=graph_results,streams=stream_results,profiles=buffer_hashes,observations=observations,
        gpu_identity=gpu_identity,actual_b12x_cache_root=str(cache_root),
        child_control_environment={key:value for key,value in os.environ.items() if key.startswith(("B12X_","CUTE_DSL_")) or key in ["CUDA_DEVICE_ORDER","CUDA_VISIBLE_DEVICES"]},
        native_coverage=[c.native_expectation(rows) for rows in c.ROWS],
        compiles=COMPILES,runtime_completed_full_launch_submissions=RUNTIME_CALLS,
        actual_runtime_source_m=sorted({row["source_m"] for row in live}),
        compile_manifests=manifests,retained_fc1_parent=parent_fc1,retained_fc1=fc1.status(),fc2=fc2.status(),
        limits=["RuntimeProxy proves full launch submission; CUDA profiler independently proves phase2 kernels",
                "No model, multi-GPU communication, SOTA or official throughput qualification"])
    c.save_new(output/"summary.json",summary)
    print(json.dumps(dict(status="arm_completed",origin=args.origin,arm=args.arm,cases=len(cases))),flush=True)
    return summary

def main():
    args=cli()
    try:
        run(args)
    except Exception as exc:
        if args.output.is_dir() and not (args.output/"failure.json").exists():
            c.save_new(args.output/"failure.json",dict(status="failed",error_type=type(exc).__name__,
                        message=str(exc),traceback=traceback.format_exc(),compiles=COMPILES,
                        runtime_calls=RUNTIME_CALLS,active_case=ACTIVE_CASE))
        raise

if __name__=="__main__":
    main()
