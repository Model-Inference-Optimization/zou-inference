"""Opt-in early import hooks. Call install() once in each new task3 process."""
from __future__ import annotations
from hashlib import sha256
import importlib.abc
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm")
PINS = {
    "v1/core/sched/scheduler.py": "7dada16d9fe3e72a00da95dd4949c3b705d47b58056077fa0defd582ea593a45",
    "v1/worker/gpu_worker.py": "df796198fbfc1576d6c8c647ba875b7f1bca3e70a9c5a09cbc45f733f84512e4",
    "v1/engine/core.py": "7f2be3a8586f9ab2ab18de73c47b03f4e6dbb130741c734d8cdc3e826438894d",
    "v1/engine/async_llm.py": "96bceac511270f3aa12fb07b2e5bbafbcb0e1b7b01c0b376ae0d00376c1dc48c",
    "v1/engine/core_client.py": "9fb49f31bf41f26fd6b4c87093d62e6a1badb51282073ba4232875ee997e3cda",
}
TARGETS = {
    "vllm.v1.core.sched.scheduler": ("Scheduler", "patch_scheduler"),
    "vllm.v1.worker.gpu_worker": ("Worker", "patch_worker"),
    "vllm.v1.engine.core": ("EngineCore", "patch_engine"),
    "vllm.v1.engine.async_llm": ("AsyncLLM", "patch_frontend"),
}
_INSTALLED = False


def verify_sources():
    for relative, expected in PINS.items():
        if sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Rebase control overlay: source changed {relative}")
    return dict(PINS)


def install():
    global _INSTALLED
    if _INSTALLED:
        return {"installed": True, "source_pins": PINS}
    if os.environ.get("TASK3_SCHEDULER_BUDGET_NODBO") != "1":
        raise RuntimeError("Explicit TASK3_SCHEDULER_BUDGET_NODBO=1 required")
    if any(name in sys.modules for name in TARGETS):
        raise RuntimeError("Install before importing scheduler, Worker, EngineCore or AsyncLLM")
    verify_sources()
    spec = importlib.util.spec_from_file_location(
        "task3_scheduler_budget_nodbo_overlay", Path(__file__).with_name("runtime_policy.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    class Loader(importlib.abc.Loader):
        def __init__(self, original, fullname):
            self.original, self.fullname = original, fullname
        def create_module(self, spec):
            create = getattr(self.original, "create_module", None)
            return create(spec) if create else None
        def exec_module(self, target):
            self.original.exec_module(target)
            class_name, patch = TARGETS[self.fullname]
            getattr(module, patch)(getattr(target, class_name))

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname not in TARGETS:
                return None
            found = importlib.machinery.PathFinder.find_spec(fullname, path)
            if found is None or found.origin is None:
                raise RuntimeError(f"Missing runtime control module {fullname}")
            if Path(found.origin).resolve() != ROOT / (fullname[5:].replace(".", "/") + ".py"):
                raise RuntimeError("Foreign vLLM runtime")
            found.loader = Loader(found.loader, fullname)
            return found

    sys.meta_path.insert(0, Finder())
    _INSTALLED = True
    return {"installed": True, "source_pins": PINS}
