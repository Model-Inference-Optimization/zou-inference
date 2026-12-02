"""Future parent-only full-frontend FC2 gate. Default mode imports no Torch/CUDA."""
from __future__ import annotations
import argparse, datetime, hashlib, json, os, pathlib, subprocess, sys, traceback
import contract as c

def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--execute", action="store_true")
    result.add_argument("--output", type=pathlib.Path)
    result.add_argument("--idle-receipt", type=pathlib.Path)
    return result

def execute(args):
    output = c.require_new_output(args.output)
    source = c.validate_source_manifest()
    group = c.require_execution_environment()
    idle = c.validate_idle_receipt(args.idle_receipt)
    preflight = c.gpu_idle_preflight()
    output.mkdir(parents=True, exist_ok=False)
    c.save_new(output/"plan.json", c.plan())
    c.save_new(output/"execution-preflight.json", dict(cgroup=group, idle=idle, hardware=preflight,
                 started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    # Child processes are serialized and each imports the full original decorated source.
    # Unique per-arm caches make compile closure and origin observations independent.
    runs = []
    for origin in c.ORIGINS:
        for arm in ("current", "next"):
            c.gpu_idle_preflight()
            arm_dir = output/(origin+"-"+arm)
            arm_dir.mkdir()
            env = os.environ.copy()
            env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
                       XDG_CACHE_HOME=str(arm_dir/"cache/xdg"),
                       TRITON_CACHE_DIR=str(arm_dir/"cache/triton"),
                       TORCH_EXTENSIONS_DIR=str(arm_dir/"cache/torch"),
                       CUDA_CACHE_PATH=str(arm_dir/"cache/cuda"),
                       TASK4_FC2_FRONTEND_PARENT=str(os.getpid()))
            cmd = c.arm_command(sys.executable,output,origin,arm,os.getpid())
            with (arm_dir/"worker.log").open("xb") as log:
                result = subprocess.run(cmd, env=env, cwd=c.ROOT, stdout=log, stderr=subprocess.STDOUT)
            runs.append(dict(origin=origin, arm=arm, returncode=result.returncode, directory=str(arm_dir)))
            c.save_new(output/("receipt-"+origin+"-"+arm+".json"), runs[-1])
            if result.returncode:
                raise RuntimeError("Full frontend arm failed; evidence preserved, no retries: "+origin+"/"+arm)
    # Import Torch only after explicit execute and successful preflights.
    import torch
    rows = []
    for origin in c.ORIGINS:
        directories = [output/(origin+"-"+arm) for arm in ("current", "next")]
        summaries = [c.read(path/"summary.json") for path in directories]
        if any(summary.get("status") != "arm_completed" for summary in summaries):
            raise RuntimeError("Incomplete arm evidence")
        if summaries[0]["weight_hashes"] != summaries[1]["weight_hashes"]:
            raise RuntimeError("Paired arms did not receive identical weight bytes")
        profile_inputs = [{(row["rows"],row["id_bytes"]):row["initial_inputs"] for row in summary["profiles"]}
                          for summary in summaries]
        if profile_inputs[0] != profile_inputs[1]:
            raise RuntimeError("Paired arms did not receive identical concrete input bytes")
        pairs = []
        for case in c.case_matrix():
            name = case_key(case)
            reference = torch.load(directories[0]/"outputs"/(name+".pt"), map_location="cpu", weights_only=True)
            actual = torch.load(directories[1]/"outputs"/(name+".pt"), map_location="cpu", weights_only=True)
            pair = metrics(reference, actual)
            pair.update(case)
            if not pair["passed"]:
                raise RuntimeError("Full frontend numeric tolerance failed: "+origin+"/"+name)
            pairs.append(pair)
        rows.append(dict(origin=origin, comparisons=pairs,
                         current=summaries[0], next=summaries[1]))
    # This qualification is for the isolated real frontends, never model/SOTA evidence.
    summary = dict(status="full_frontend_AB_gate_passed", GPU_used=True, source=source,
                   geometry=c.GEOMETRY, arms=runs, origins=rows,
                   tolerances=c.TOLERANCES, model_qualified=False, speed_claim=None,
                   limitations=["No four-rank collective/model composition",
                       "Runtime sourceM coverage is exactly the observed records, not all factory objects",
                       "Official complete profile suite remains required"])
    c.save_new(output/"summary.json", summary)
    return summary

def case_key(case):
    return "m"+str(case["rows"])+"-i"+str(case["id_bytes"]*8)+"-"+case["ownership"]+"-"+case["case"]

def metrics(reference, actual):
    import torch
    if reference.shape != actual.shape:
        raise RuntimeError("Paired output shape differs")
    x, y = reference.float(), actual.float()
    zero = not torch.count_nonzero(x).item() and not torch.count_nonzero(y).item()
    result = dict(relative_l2=float((x-y).norm()/x.norm().clamp_min(1e-8)),
                  cosine=1.0 if zero else float(torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0)),
                  finite=bool(torch.isfinite(x).all() and torch.isfinite(y).all()))
    result["passed"] = result["finite"] and result["relative_l2"] <= .03 and result["cosine"] >= .999
    return result

def main(argv=None):
    args = parser().parse_args(argv)
    if not args.execute:
        if args.idle_receipt:
            raise ValueError("--idle-receipt applies only to explicit execution")
        result = c.plan()
        if args.output:
            output = c.require_new_output(args.output)
            output.mkdir(parents=True, exist_ok=False)
            c.save_new(output/"cpu-plan.json", result)
        print(json.dumps(result, indent=2))
        return 0
    if args.output is None or args.idle_receipt is None:
        raise ValueError("--execute requires explicit new --output and --idle-receipt")
    try:
        result = execute(args)
    except Exception as exc:
        if args.output and args.output.is_dir() and not (args.output/"failure.json").exists():
            c.save_new(args.output/"failure.json", dict(status="failed", GPU_used="possible after explicit execute",
                        error_type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc()))
        raise
    print(json.dumps(dict(status=result["status"], output=str(args.output))))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
