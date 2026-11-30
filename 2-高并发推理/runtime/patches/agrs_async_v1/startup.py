"""Explicit callable entry point for task3 sitecustomize; import is inert.

No startup file is edited by this module. Call install_from_env() from a task3
worker startup hook, before model construction, to use the named flags below.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys


def _load(filename):
    name = "task3_overlay_" + filename.removesuffix(".py")
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def install_from_env():
    installed = {}
    if os.environ.get("TASK3_AGRS_ASYNC") == "1":
        installed["agrs_async"] = _load("agrs_async_v1.py").install(
            allow_cuda_graph=os.environ.get("TASK3_AGRS_ALLOW_CUDA_GRAPH") == "1"
        )
    if os.environ.get("TASK3_DBO_RECURSIVE_MERGE") == "1":
        installed["dbo_recursive_merge"] = _load("dbo_recursive_merge.py").install_from_env()
    if os.environ.get("TASK3_DSPARK_AUX_GUARD") == "1":
        installed["dspark_aux_guard"] = _load("dspark_aux_guard.py").install_from_env()
    if installed:
        print(f"[task3-overlay] installed process-local patches: {installed}", file=sys.stderr, flush=True)
    return installed
