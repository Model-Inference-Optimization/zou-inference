#!/usr/bin/env python3
"""Prepare/launch one explicitly supported Task4 workload-router candidate.

The generic launcher and all baseline sources remain untouched. --prepare-only
writes a fresh configuration; it never invokes the launcher or queries GPUs.
"""
from pathlib import Path
import argparse
import copy
import datetime
import hashlib
import json
import os
import subprocess
import sys
import uuid

ROOT = Path("/home/zoujiarui/aiinfra/task4")
TEMPLATE = "candidate-002-workload-router.json"
COMBINATION_TEMPLATE = "candidate-005-workload-router-expandable-cumem.json"
SUPPORTED_TEMPLATES = {
    TEMPLATE: "candidate-002-workload-router",
    COMBINATION_TEMPLATE: "candidate-005-workload-router-expandable-cumem",
}
SCHEDULER = "task4_workload_router.scheduler.WorkloadAsyncScheduler"
DERIVED_ENV = ("TASK4_LAUNCH_GENERATION", "TASK4_WORKLOAD_GENERATION",
               "TASK4_WORKLOAD_SNAPSHOT_DIR")

def validate_template(config, root, template_name=TEMPLATE):
    root = Path(root).resolve()
    if template_name not in SUPPORTED_TEMPLATES:
        raise ValueError("Unsupported template name")
    if not isinstance(config, dict):
        raise ValueError("Candidate template must be a JSON object")
    if config.get("id") != SUPPORTED_TEMPLATES[template_name]:
        raise ValueError("Template id does not match the selected supported template")
    argv, env = config.get("argv"), config.get("environment")
    if not isinstance(argv,list) or not argv or not all(isinstance(x,str) for x in argv):
        raise ValueError("argv must be a nonempty list of strings")
    if not isinstance(env,dict) or not all(isinstance(k,str) and isinstance(v,str)
                                          for k,v in env.items()):
        raise ValueError("environment must contain string keys and values")
    if config.get("gpu_ids") != [4,5,6,7] or env.get("CUDA_VISIBLE_DEVICES") != "4,5,6,7":
        raise ValueError("Only physical GPUs 4-7 are supported")
    if config.get("cwd") != str(root):
        raise ValueError("Candidate cwd must be task4")
    if template_name == COMBINATION_TEMPLATE:
        if env.get("PYTORCH_CUDA_ALLOC_CONF") != "expandable_segments:True":
            raise ValueError("Combined candidate requires expandable_segments:True")
        if argv.count("--enable-cumem-allocator") != 1:
            raise ValueError("Combined candidate requires exactly one cumem allocator flag")
        if env.get("TASK4_WORKLOAD_REQUEST_EVENTS") != "1":
            raise ValueError("Combined candidate requires request event observability")
        if argv.count("--profiler-config") != 1:
            raise ValueError("Combined candidate requires one profiler config")
        idx = argv.index("--profiler-config") + 1
        if idx >= len(argv):
            raise ValueError("Missing profiler config value")
        try:
            profiler = json.loads(argv[idx])
        except (TypeError, ValueError) as exc:
            raise ValueError("Malformed profiler config") from exc
        if (not isinstance(profiler, dict)
                or not isinstance(profiler.get("torch_profiler_dir"), str)
                or not Path(profiler["torch_profiler_dir"]).resolve().is_relative_to(root/"results")):
            raise ValueError("Combined candidate profiler output must be under task4/results")
    for flag,value in (("TASK4_RUNTIME","1"),("TASK4_WORKLOAD_ROUTER","1"),
                       ("TASK4_PREFIX_AFFINITY","0"),("TASK3_PHASE_COORD","0")):
        if env.get(flag) != value:
            raise ValueError("Unexpected candidate switch: "+flag)
    if argv.count("--scheduler-cls") != 1:
        raise ValueError("Exactly one scheduler selection is required")
    idx=argv.index("--scheduler-cls")+1
    if idx>=len(argv) or argv[idx]!=SCHEDULER:
        raise ValueError("Candidate must use WorkloadAsyncScheduler")
    if argv.count("--api-server-count")!=1:
        raise ValueError("Explicit single frontend is required")
    idx=argv.index("--api-server-count")+1
    if idx>=len(argv) or argv[idx]!="1":
        raise ValueError("Workload candidate supports one API frontend")
    first_path=env.get("PYTHONPATH","").split(":")[0]
    if first_path!=str(root/"runtime/candidates/workload_router"):
        raise ValueError("Candidate-specific entrypoint must be first in PYTHONPATH")
    if not isinstance(config.get("log"),str):
        raise ValueError("Candidate log must be a path")
    if not Path(config["log"]).resolve().is_relative_to(root/"results"):
        raise ValueError("Candidate log must be under task4/results")

def prepare(root=ROOT, template_name=TEMPLATE):
    root=Path(root).resolve()
    if template_name not in SUPPORTED_TEMPLATES:
        raise ValueError("Unsupported template name")
    template_path=root/"configs"/template_name
    template_bytes=template_path.read_bytes()
    config=json.loads(template_bytes)
    validate_template(config,root,template_name)
    prepared=copy.deepcopy(config)
    generation=uuid.uuid4().hex
    now=datetime.datetime.now(datetime.timezone.utc)
    run_id=SUPPORTED_TEMPLATES[template_name]+"-"+now.strftime("%Y%m%dT%H%M%SZ")+"-"+generation[:12]
    result_dir=root/"results"/run_id
    if result_dir.exists():
        raise FileExistsError("Generated result directory already exists")
    prepared["id"]=run_id
    prepared["created_utc"]=now.isoformat()
    prepared["log"]=str(result_dir/"service.log")
    if template_name == COMBINATION_TEMPLATE:
        index = prepared["argv"].index("--profiler-config") + 1
        profiler = json.loads(prepared["argv"][index])
        profiler["torch_profiler_dir"] = str(result_dir/"profiles")
        prepared["argv"][index] = json.dumps(profiler)
    env=prepared["environment"]
    for key in DERIVED_ENV:
        env.pop(key,None)
    # Persist generation in the config so generic launch's effective config and
    # every spawned Python process receive the exact same launch generation.
    env["TASK4_LAUNCH_GENERATION"]=generation
    env["TASK4_WORKLOAD_SNAPSHOT_ROOT"]=str(result_dir/"workload-snapshots")
    prepared["provenance"]={
        **prepared.get("provenance",{}),
        "template_config":"configs/"+template_name,
        "template_sha256":hashlib.sha256(template_bytes).hexdigest(),
        "status":"prepared-not-launched",
        "launcher_interface":"candidate wrapper sets fresh generation in configuration",
    }
    config_path=root/"configs"/(run_id+".json")
    # Exclusive create protects all previous prepared configurations/evidence.
    with config_path.open("x") as output:
        json.dump(prepared,output,indent=2)
        output.write("\n")
    return {
        "id":run_id, "generation":generation, "config":str(config_path),
        "log":prepared["log"],
        "snapshot_root":env["TASK4_WORKLOAD_SNAPSHOT_ROOT"],
        "template_sha256":hashlib.sha256(template_bytes).hexdigest(),
        "prepared_only":True,
    }

def launch(prepared, root=ROOT, runner=subprocess.run):
    # Generic launch merges this sanitized parent environment with the generated
    # configuration. Old derived values must not survive that merge.
    env=os.environ.copy()
    for key in DERIVED_ENV:
        env.pop(key,None)
    result=runner([sys.executable,str(Path(root)/"scripts/launch_candidate.py"),
                   Path(prepared["config"]).name],env=env,check=True)
    return result

def main(argv=None, root=ROOT):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template",choices=tuple(SUPPORTED_TEMPLATES),default=TEMPLATE)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args(argv)
    prepared=prepare(root,args.template)
    print(json.dumps(prepared),flush=True)
    if not args.prepare_only:
        launch(prepared,root)
    return prepared

if __name__=="__main__":
    main()
