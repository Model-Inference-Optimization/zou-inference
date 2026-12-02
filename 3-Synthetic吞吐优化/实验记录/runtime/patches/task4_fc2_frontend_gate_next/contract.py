"""Stdlib-only immutable contract and CPU planning for a future FC2 GPU gate."""
from __future__ import annotations
import hashlib, json, os, pathlib, re, socket, subprocess, time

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

def validate_source_manifest(manifest=None):
    manifest = read(SOURCE_MANIFEST) if manifest is None else manifest
    if manifest.get("geometry") != GEOMETRY:
        raise RuntimeError("Gate source geometry differs")
    for path, digest in manifest["sources"].items():
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest) or sha(path) != digest:
            raise RuntimeError("Pinned FC2 gate source drift: "+path)
    for directory, inventory in manifest.get("package_trees", {}).items():
        actual = {str(path.resolve()): sha(path) for path in sorted(pathlib.Path(directory).rglob("*")) if path.is_file()}
        if actual != inventory:
            raise RuntimeError("Pinned FC2 package tree drift: "+directory)
    return manifest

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
                    "input/scratch/output guards", "changed-input graphs", "private-stream isolation"],
                pending=["GPU execution", "all requested runtime sourceM coverage",
                         "fresh full-worker composition", "complete official profiles"])

def arm_command(python, output, origin, arm, parent_pid):
    if origin not in ORIGINS or arm not in ("current", "next") or parent_pid <= 0:
        raise ValueError("Invalid isolated arm identity")
    arm_dir = pathlib.Path(output)/(origin+"-"+arm)
    return [str(python), str(PACKAGE/"worker.py"), "--execute", "--origin", origin,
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
