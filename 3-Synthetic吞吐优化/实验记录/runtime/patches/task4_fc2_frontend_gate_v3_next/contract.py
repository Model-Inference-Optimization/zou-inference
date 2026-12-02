"""Stdlib-only immutable contract and CPU planning for a future FC2 GPU gate."""
from __future__ import annotations
import functools, hashlib, json, os, pathlib, re, socket, subprocess, sys, time

ROOT = pathlib.Path("/home/zoujiarui/aiinfra/task4")
PACKAGE = pathlib.Path(__file__).resolve().parent
GEOMETRY = dict(global_E=256, local_E=64, H=4096, I=2048, topk=6)
ROWS = (128, 257, 512, 1137, 4288, 8576)
ID_BYTES = (4, 8)
NUMERIC_CASES = ("random", "nonlocal_only", "invalid_global", "skew_one",
                 "ragged_expert_tail", "zero_input", "zero_route")
OWNERSHIP = ("identity", "permuted")
ORIGINS = ("mapped_bf16", "prequant_fp8")
MODULES = dict(mapped_bf16="task3_fusion_impl", prequant_fp8="task3_fp8_impl")
TOLERANCES = dict(relative_l2_max=0.03, cosine_min=0.999, finite=True)
EXACT_ZERO = {"nonlocal_only", "invalid_global", "zero_input", "zero_route"}
SOURCE_MANIFEST = PACKAGE/"source-manifest.json"

def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(pathlib.Path(path).read_text())

def save_new(path, data):
    path = pathlib.Path(path)
    with path.open("x") as output:
        json.dump(data, output, indent=2)
        output.write("\n")

def validate_geometry(geometry):
    if geometry != GEOMETRY:
        raise ValueError("Only E256/localE64 H4096 I2048 topk6 is qualified")
    return geometry

def case_matrix():
    validate_geometry(GEOMETRY)
    return [dict(rows=rows, id_bytes=width, case=case, ownership=ownership)
            for rows in ROWS for width in ID_BYTES
            for case in NUMERIC_CASES for ownership in OWNERSHIP]

TRUSTED_V2_MANIFEST = ROOT/"runtime/patches/task4_fc2_frontend_gate_v2_next/source-manifest.json"
TRUSTED_V2_SHA256 = "a3f66b89813be78a144148ea47d9a77ce6fba2f34881e5d7ee161777ba4f6177"
REQUIRED_TREE_NAMES = ("task4_operator_next", "task4_attention_second", "task4_packet_vector",
    "task4_fc2_serving", "task4_fc2_metadata", "task4_fc2_serving_next", "task4_qnorm_fc2_coverage_next")
NEW_SOURCE_NAMES = ("contract.py", "gate.py", "worker.py", "test_cpu.py", "README.md", "__init__.py", "inherited-source-manifest.json")

def expected_source_closure():
    inherited = PACKAGE/"inherited-source-manifest.json"
    if sha(TRUSTED_V2_MANIFEST) != TRUSTED_V2_SHA256 or sha(inherited) != TRUSTED_V2_SHA256:
        raise RuntimeError("Trusted frozen v2 manifest hash differs")
    allowed = set(NEW_SOURCE_NAMES) | {"source-manifest.json"}
    actual_files = {str(path.relative_to(PACKAGE)) for path in PACKAGE.rglob("*") if path.is_file()}
    if actual_files != allowed:
        raise RuntimeError("Exact new harness inventory differs")
    base = read(inherited)
    trees = base.get("package_trees")
    required = {str(ROOT/"runtime/patches"/name) for name in REQUIRED_TREE_NAMES}
    if not isinstance(trees,dict) or set(trees) != required or len(base.get("sources",{})) != 1174:
        raise RuntimeError("Trusted v2 source/tree closure differs")
    sources = dict(base["sources"])
    sources[str(TRUSTED_V2_MANIFEST)] = TRUSTED_V2_SHA256
    for name in NEW_SOURCE_NAMES:
        path = PACKAGE/name
        if str(path) in sources:
            raise RuntimeError("Unexpected inherited/new source collision")
        sources[str(path)] = sha(path)
    return base, sources, trees

def validate_source_manifest(manifest=None):
    manifest = read(SOURCE_MANIFEST) if manifest is None else manifest
    base, expected_sources, expected_trees = expected_source_closure()
    if manifest.get("geometry") != GEOMETRY:
        raise RuntimeError("Gate source geometry differs")
    if manifest.get("sources") != expected_sources:
        raise RuntimeError("Exact inherited/new source closure drift or missing source")
    if manifest.get("package_trees") != expected_trees:
        raise RuntimeError("Exact mandatory seven-package closure differs")
    for path, digest in expected_sources.items():
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest) or sha(path) != digest:
            raise RuntimeError("Pinned FC2 gate source drift: "+path)
    for directory, inventory in expected_trees.items():
        actual = {str(path.resolve()): sha(path) for path in sorted(pathlib.Path(directory).rglob("*")) if path.is_file()}
        if actual != inventory:
            raise RuntimeError("Pinned FC2 package tree drift: "+directory)
    if manifest.get("b12x_python_inventory") != base.get("b12x_python_inventory") or manifest.get("interpreter") != base.get("interpreter"):
        raise RuntimeError("Inherited B12X/interpreter contract differs")
    validate_required_sources(manifest)
    return manifest

def poison_stream_buffers(left, right):
    """Invalidate eager answers before stream handoff; no-op must leave NaNs."""
    for buffers, pattern in ((left,0xA5),(right,0x5A)):
        buffers["scratch"].fill_(pattern)
        buffers["out"].fill_(float("nan"))

def validate_stream_submissions(records, origin, expectation, expected_cases):
    # Python records prove completed full-call submissions only. CUDA stream
    # execution is independently required by poisoned output/oracle checks.
    if not isinstance(records,list) or len(records)!=2:
        raise RuntimeError("Exactly two private-stream full submissions required")
    for row, case in zip(records,expected_cases):
        if row.get("origin") != MODULES[origin]+"._DynamicMoEW4A8Launch" or row.get("case") != case:
            raise RuntimeError("Private-stream submission identity differs")
        if row.get("external_fc2") is not expectation["external_fc2"]:
            raise RuntimeError("Private-stream native/external coverage differs")
        if expectation["external_fc2"] and row.get("source_m") != expectation["planned_tile_m"]:
            raise RuntimeError("Private-stream actual external sourceM differs")
    return True

def ownership_map(kind, generation=0):
    if kind not in OWNERSHIP or generation not in (0, 1, 2, 3, 4):
        raise ValueError("Unsupported ownership case")
    owned = list(range(64)) if kind == "identity" else list(range(1, 256, 4))
    local = list(range(64)) if kind == "identity" else [(i*17+5)%64 for i in range(64)]
    if generation:
        owned = [(value+generation)%256 for value in owned]
        local = local[-generation:]+local[:-generation]
    mapping = [-1]*256
    for gid, lid in zip(owned, local):
        mapping[gid] = lid
    if sorted(value for value in mapping if value >= 0) != list(range(64)):
        raise RuntimeError("Ownership mapping must retain each local expert exactly once")
    return mapping, owned

def plan():
    source = validate_source_manifest()
    return dict(schema=1, status="CPU_plan_only", GPU_used=False,
                numerical_qualification=False, sources=source["sources"],
                geometry=GEOMETRY, origins=MODULES, rows=list(ROWS), id_bytes=list(ID_BYTES),
                numeric_cases=list(NUMERIC_CASES), ownership_maps=list(OWNERSHIP),
                cases_per_arm=len(case_matrix()), arms=["current", "next"],
                fresh_processes=4, tolerances=TOLERANCES, exact_zero_cases=sorted(EXACT_ZERO),
                retained_fc1="paired_compact_a with register-quant parent chain",
                graph_replays="two changed activation/route/ownership states per row/id width",
                streams="two independent full binding/scratch/output/input sets per row/id width",
                required_evidence=["genuine decorated launcher provenance", "runtime completed full calls",
                    "profiler CUDA phase2 launches", "sourceM/external compile closure",
                    "input/scratch/output guards", "changed-input graphs", "poisoned private-stream outputs and two completed full submissions"],
                native_planner_rules=native_planner_rules(),
                native_coverage=[native_expectation(rows) for rows in ROWS],
                graph_states=GRAPH_STATES,stream_states=STREAM_STATES,
                observations_per_arm=len(expected_observation_keys()),
                pending=["GPU execution", "all requested runtime sourceM coverage",
                         "fresh full-worker composition", "complete official profiles"])

def arm_command(python, output, origin, arm, parent_pid):
    if origin not in ORIGINS or arm not in ("current", "next") or parent_pid <= 0:
        raise ValueError("Invalid isolated arm identity")
    arm_dir = pathlib.Path(output)/(origin+"-"+arm)
    return [str(VENV_PYTHON), str(PACKAGE/"worker.py"), "--execute", "--origin", origin,
            "--arm", arm, "--output", str(arm_dir), "--source-sha", sha(SOURCE_MANIFEST),
            "--parent-pid", str(parent_pid)]

def require_new_output(value):
    path = pathlib.Path(value).resolve()
    if not path.is_relative_to(ROOT/"results") or path == ROOT/"results":
        raise ValueError("New output must be a child of task4/results")
    if path.exists():
        raise ValueError("Output already exists; preserve all evidence")
    return path

def require_execution_environment():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "4":
        raise RuntimeError("Execution requires dedicated physical GPU4 visibility only")
    if not os.sched_getaffinity(0) or not os.sched_getaffinity(0) <= set(range(96, 192)):
        raise RuntimeError("CPU affinity must stay in96-191")
    cgroup = pathlib.Path("/proc/self/cgroup").read_text()
    if "/task4-codex.slice/" not in cgroup:
        raise RuntimeError("Execute CPU/GPU work only in task4-codex.slice")
    require_venv_identity(sys.executable,sys.prefix)
    return cgroup.strip()

def validate_idle_receipt(path, now=None):
    path = pathlib.Path(path).resolve()
    if not path.is_relative_to(ROOT/"results"):
        raise ValueError("Idle receipt must be stored in task4/results")
    receipt = read(path)
    age = (time.time() if now is None else now)-receipt.get("checked_epoch", 0)
    if age < 0 or age > 120:
        raise RuntimeError("Idle/no-benchmark receipt must be no more than120seconds old")
    required = ["observed_job_inventory_clear", "all_saved_control_receipts_reconciled",
                "no_local_benchmark_controller", "scheduler_drained", "model_service_stopped"]
    if not all(receipt.get(key) is True for key in required):
        raise RuntimeError("Idle receipt lacks exact service/benchmark clearance")
    if receipt.get("gpu_ids") != [4, 5, 6, 7]:
        raise RuntimeError("Idle receipt must cover physicalGPU4-7")
    if not receipt.get("evidence") or not isinstance(receipt["evidence"], list):
        raise RuntimeError("Idle receipt must reference exact ownership/job evidence")
    return dict(path=str(path), sha256=sha(path), scope=receipt.get("scope", "bounded observed inventory"))

def gpu_idle_preflight():
    busy = subprocess.check_output(["nvidia-smi", "-i", "4,5,6,7",
        "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], text=True).strip()
    if busy:
        raise RuntimeError("GPU4-7 compute inventory must be empty; exact parent transition required")
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 8001)) == 0:
            raise RuntimeError("Model port8001 remains active")
    return dict(gpu_ids=[4, 5, 6, 7], compute_processes=[], model_port8001_open=False)

def compare_metrics(reference, candidate):
    # CPU helper used on lists by tests; GPU tensors are compared in parent after loading.
    import math
    if len(reference) != len(candidate):
        raise ValueError("Output shape mismatch")
    finite = all(math.isfinite(value) for value in candidate)
    xnorm = math.sqrt(sum(value*value for value in reference))
    ynorm = math.sqrt(sum(value*value for value in candidate))
    error = math.sqrt(sum((x-y)*(x-y) for x, y in zip(reference, candidate)))
    cosine = 1.0 if xnorm == 0 and ynorm == 0 else (
        sum(x*y for x, y in zip(reference, candidate))/(xnorm*ynorm) if xnorm*ynorm else 0.0)
    relative = error/max(xnorm, 1e-8)
    return dict(relative_l2=relative, cosine=cosine, finite=finite,
                passed=finite and relative <= .03 and cosine >= .999)

# V2 distinguishes native regression coverage from the actual dense FC2 overlay.
VENV=pathlib.Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3")
VENV_PYTHON=VENV/"bin/python"
B12X = VENV/"lib/python3.12/site-packages/b12x"

def require_venv_identity(executable,prefix):
    if pathlib.Path(os.path.abspath(executable))!=VENV_PYTHON or pathlib.Path(os.path.abspath(prefix))!=VENV:
        raise RuntimeError("Execution requires exact pinned venv executable and sys.prefix")
    return True
MANDATORY_B12X = (
 "__init__.py", "_lib/meta.py", "_lib/compiler.py", "_lib/runtime_control.py",
 "moe/fused_moe/__init__.py", "moe/fused_moe/api.py", "moe/fused_moe/_compat.py",
 "moe/fused_moe/_impl.py", "moe/fused_moe/_preparation.py", "moe/fused_moe/planning.py",
 "moe/fused_moe/weights.py", "preparation/types.py", "_lib/gating.py",
 "preparation/__init__.py","preparation/device.py","moe/fused_moe/_tuning.py",
 "moe/fused_moe/execution.py","moe/fused_moe/source.py","moe/fused_moe/trellis_layout.py",
 "moe/fused_moe/config.py")
GRAPH_STATES = (
 dict(name="changed_random_1", case="random", ownership="identity", generation=1, poison=False),
 dict(name="changed_ownership_2", case="random", ownership="permuted", generation=2, poison=False),
 dict(name="poisoned_nonlocal", case="nonlocal_only", ownership="permuted", generation=2, poison=True),
 dict(name="poisoned_invalid", case="invalid_global", ownership="identity", generation=1, poison=True),
 dict(name="poisoned_zero_route", case="zero_route", ownership="permuted", generation=1, poison=True),
 dict(name="poisoned_ragged", case="ragged_expert_tail", ownership="identity", generation=2, poison=True))
STREAM_STATES = (
 dict(name="stream_a", case="random", ownership="identity", generation=3),
 dict(name="stream_b", case="ragged_expert_tail", ownership="permuted", generation=4))

def validate_required_sources(manifest):
    mandatory = {str(B12X/relative) for relative in MANDATORY_B12X}
    mandatory.add(str(VENV/"pyvenv.cfg"))
    mandatory |= {str(PACKAGE/name) for name in ("contract.py","gate.py","worker.py","test_cpu.py","__init__.py")}
    if not mandatory <= set(manifest.get("sources",{})):
        raise RuntimeError("Mandatory public API or harness source pin missing")
    inventory = manifest.get("b12x_python_inventory")
    if not isinstance(inventory,dict) or not inventory or not {str(B12X/r) for r in MANDATORY_B12X} <= set(inventory):
        raise RuntimeError("Complete B12X Python source inventory required")
    actual = {str(path.resolve()):sha(path) for path in sorted(B12X.rglob("*.py"))}
    if actual != inventory or any(manifest["sources"].get(path)!=digest for path,digest in inventory.items()):
        raise RuntimeError("B12X source inventory or source pins differ")
    interpreter=VENV_PYTHON
    expected_interpreter=dict(executable=str(interpreter),prefix=str(VENV),
                              binary_path=str(interpreter.resolve()),binary_sha256=sha(interpreter.resolve()),
                              pyvenv_cfg=str(VENV/"pyvenv.cfg"),pyvenv_cfg_sha256=sha(VENV/"pyvenv.cfg"))
    if manifest.get("interpreter") != expected_interpreter:
        raise RuntimeError("Pinned execution interpreter differs")

@functools.lru_cache(maxsize=1)
def native_planner_rules():
    """Read exact threshold/formula AST from pinned source, without importing it."""
    import ast
    path = B12X/"moe/fused_moe/_impl.py"
    tree = ast.parse(path.read_text())
    function = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="_select_dynamic_tile_mn")
    branch = next(n for n in function.body if isinstance(n,ast.If) and
                  ast.unparse(n.test)=="_is_w4a8_quant_mode(quant_mode)")
    thresholds=[]
    for node in branch.body:
        if not isinstance(node,ast.If) or not isinstance(node.test,ast.Compare):continue
        test=node.test
        if not isinstance(test.left,ast.Name) or test.left.id!="routed_rows":continue
        comparator=test.comparators[0]
        if not (isinstance(comparator,ast.BinOp) and isinstance(comparator.op,ast.Mult) and
                isinstance(comparator.left,ast.Constant) and isinstance(comparator.right,ast.Name) and
                comparator.right.id=="num_experts"):continue
        ret=next((n for n in node.body if isinstance(n,ast.Return)),None)
        if ret is None or not isinstance(ret.value,ast.Tuple):continue
        thresholds.append((type(test.ops[0]).__name__,comparator.left.value,ret.value.elts[0].value))
    fallback=next(n for n in branch.body if isinstance(n,ast.Return)).value.elts[0].value
    if thresholds != [("GtE",36,64),("Gt",16,32)] or fallback!=16:
        raise RuntimeError("Unsupported upstream W4A8 threshold rule; label a new contract")
    ownership = ROOT/"runtime/patches/b12x_research/planner_research/ownership_planner.py"
    owner_tree=ast.parse(ownership.read_text())
    expected=next(n.value for n in ast.walk(owner_tree) if isinstance(n,ast.Assign) and
                  any(isinstance(t,ast.Name) and t.id=="expected" for t in n.targets))
    if ast.dump(expected) != ast.dump(ast.parse("(query.routed_rows * local_e + global_experts - 1) // global_experts",mode="eval").body):
        raise RuntimeError("Unsupported ownership route-density formula")
    for name in ("task3_dynamic_mapped.py","../../agrs_fp8_research/task3_fp8_dynamic.py"):
        file=(ROOT/"runtime/patches/b12x_research/fusion_research"/name).resolve()
        dynamic_tree=ast.parse(file.read_text())
        assignments={target.attr:node.value for node in ast.walk(dynamic_tree) if isinstance(node,ast.Assign)
                     for target in node.targets if isinstance(target,ast.Attribute)}
        if "w4a8_m32_materialized" in assignments:
            raise RuntimeError("Native M32 external coverage changed")
        external=assignments.get("external_materialized_fc2")
        if ast.unparse(external)!="self.external_materialized_fc1":
            raise RuntimeError("Upstream external FC2 rule changed")
    return dict(thresholds=thresholds,fallback=fallback,formula=ast.unparse(expected),
                standard_n128_external_source_m=[64,128])

def native_expectation(rows, rules=None):
    if rows not in ROWS:raise ValueError("Unsupported row capacity")
    rules=native_planner_rules() if rules is None else rules
    expected=(rows*GEOMETRY["topk"]*GEOMETRY["local_E"]+GEOMETRY["global_E"]-1)//GEOMETRY["global_E"]
    tile=rules["fallback"]
    for operator,factor,value in rules["thresholds"]:
        if (expected>=factor*64 if operator=="GtE" else expected>factor*64):
            tile=value;break
    external=tile in rules["standard_n128_external_source_m"]
    return dict(rows=rows,expected_local_routes=expected,planned_tile_m=tile,
                external_fc2=external,coverage="candidate_FC2" if external else "native_monolithic_regression")

def expected_observation_keys():
    keys=set()
    for row in case_matrix():
        keys.add("numeric|"+case_key(row))
    for rows in ROWS:
        for width in ID_BYTES:
            prefix="m"+str(rows)+"-i"+str(width*8)
            keys.update("graph|"+prefix+"-"+state["name"] for state in GRAPH_STATES)
            keys.update("stream|"+prefix+"-"+state["name"] for state in STREAM_STATES)
    return keys

def case_key(case):
    return "m"+str(case["rows"])+"-i"+str(case["id_bytes"]*8)+"-"+case["ownership"]+"-"+case["case"]

def child_environment(parent, arm_dir, parent_pid, gpu_uuid):
    arm_dir=pathlib.Path(arm_dir)
    env={key:value for key,value in parent.items() if not (
        key.startswith(("B12X_","CUTE_DSL_","CUTLASS_")) or key in
        {"XDG_CACHE_HOME","TRITON_CACHE_DIR","TORCH_EXTENSIONS_DIR","CUDA_CACHE_PATH","VLLM_CACHE_ROOT","PYTHONPATH","PYTHONHOME"})}
    env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONNOUSERSITE="1",
               CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES="4",
               XDG_CACHE_HOME=str(arm_dir/"cache/xdg"),
               B12X_COMPILE_CACHE_DIR=str(arm_dir/"cache/b12x-compile"),
               CUTE_DSL_CACHE_DIR=str(arm_dir/"cache/cute"),
               TRITON_CACHE_DIR=str(arm_dir/"cache/triton"),
               TORCH_EXTENSIONS_DIR=str(arm_dir/"cache/torch"),
               CUDA_CACHE_PATH=str(arm_dir/"cache/cuda"),
               TASK4_FC2_FRONTEND_PARENT=str(parent_pid),TASK4_FC2_EXPECTED_GPU4_UUID=gpu_uuid)
    return env

def require_gpu_uuid(expected, reported=None, compute_rows=None, pid=None):
    if not isinstance(expected,str) or not re.fullmatch(r"GPU-[A-Za-z0-9-]+",expected):
        raise RuntimeError("Missing exact requested physical GPU4 UUID")
    if reported is not None:
        text=str(reported)
        if not text.startswith("GPU-"):text="GPU-"+text
        if text.lower()!=expected.lower():raise RuntimeError("Actual CUDA context UUID differs from physicalGPU4")
    if compute_rows is not None:
        actual={uuid for process,uuid in compute_rows if process==pid}
        if actual!={expected}:raise RuntimeError("CUDA process is not on exactly expected physicalGPU4")
    if reported is None and compute_rows is None:raise RuntimeError("Actual context UUID evidence missing")
    return True

def validate_observations(rows):
    expected=expected_observation_keys()
    if not isinstance(rows,list) or len(rows)!=len(expected) or {row.get("key") for row in rows}!=expected:
        raise RuntimeError("Incomplete or duplicated numeric/graph/stream observation matrix")
    bykey={}
    for row in rows:
        if not isinstance(row.get("inputs"),dict) or not row["inputs"] or not all(
            isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value) for value in row["inputs"].values()):
            raise RuntimeError("Concrete paired input hashes required")
        if not re.fullmatch("[0-9a-f]{64}",str(row.get("output_sha256",""))):
            raise RuntimeError("Paired output file hash required")
        basename=row["key"].replace("|","--")+".pt"
        if row.get("file")!="outputs/"+basename or row.get("input_file")!="inputs/"+basename:
            raise RuntimeError("Unexpected paired input/output path")
        if not re.fullmatch("[0-9a-f]{64}",str(row.get("input_file_sha256",""))):
            raise RuntimeError("Persisted concrete input file hash required")
        if not all(row.get(key) is True for key in ("guards","inputs_unchanged","finite")):
            raise RuntimeError("Observation lacks complete guards/input/finite evidence")
        bykey[row["key"]]=row
    return bykey

def pair_observations(reference,candidate):
    left,right=validate_observations(reference),validate_observations(candidate)
    for key in left:
        if left[key]["inputs"]!=right[key]["inputs"]:
            raise RuntimeError("Paired changed-state concrete inputs differ: "+key)
    return [(left[key],right[key]) for key in sorted(left)]
