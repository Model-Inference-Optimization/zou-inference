"""Candidate-only bootstrap composition; never imported by baseline PYTHONPATH."""
import os
import re
import runpy
import sys
from pathlib import Path

ROOT = Path("/home/zoujiarui/aiinfra/task4")
_SENTINEL = "_task4_workload_candidate_bootstrapped"

def configure(environ=None, run_path=None, install_workload=None, state=None):
    env = os.environ if environ is None else environ
    runner = runpy.run_path if run_path is None else run_path
    process_state = sys if state is None else state
    if env.get("TASK4_RUNTIME") != "1":
        return {"active": False, "reason": "runtime-disabled"}
    if getattr(process_state, _SENTINEL, False):
        return {"active": env.get("TASK4_WORKLOAD_ROUTER") == "1", "reason": "already-composed"}

    active = env.get("TASK4_WORKLOAD_ROUTER") == "1"
    if not active:
        # Candidate PYTHONPATH alone does not opt into any new optimization.
        runner(str(ROOT/"runtime/sitecustomize.py"))
        setattr(process_state, _SENTINEL, True)
        return {"active": False, "reason": "router-disabled"}

    if env.get("TASK4_PREFIX_AFFINITY") == "1":
        raise ValueError("Disable old prefix affinity before workload routing")
    if env.get("TASK3_PHASE_COORD") == "1":
        raise ValueError("Workload routing candidate requires native async scheduling")
    generation = env.get("TASK4_LAUNCH_GENERATION", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", generation):
        raise ValueError("Launcher must supply a fresh TASK4_LAUNCH_GENERATION")
    snapshot_root_value = env.get("TASK4_WORKLOAD_SNAPSHOT_ROOT", "")
    if not snapshot_root_value:
        raise ValueError("Missing candidate snapshot root")
    snapshot_root = Path(snapshot_root_value).resolve()
    if not snapshot_root.is_relative_to(ROOT/"results"):
        raise ValueError("Snapshot root must be under task4/results")
    snapshot_dir = snapshot_root/generation
    for key, value in (("TASK4_WORKLOAD_GENERATION",generation),
                       ("TASK4_WORKLOAD_SNAPSHOT_DIR",str(snapshot_dir))):
        if key in env and env[key] != value:
            raise ValueError("Stale/mismatched workload generation environment: "+key)
        env[key] = value

    # Existing patches are installed exactly once in this Python process,
    # before the workload-aware frontend wrapper imports core_client.
    runner(str(ROOT/"runtime/reference_bootstrap.py"))
    if install_workload is None:
        from task4_workload_router import install as install_workload
    install_workload()
    setattr(process_state, _SENTINEL, True)
    return {"active": True, "generation": generation,
            "snapshot_dir": str(snapshot_dir)}
