"""Explicit early bootstrap: source-pinned config extension plus actual transport.

Invoke install() from the task3 process startup before importing vllm.config.
This module never writes installed packages or starts a GPU/service.
"""
from __future__ import annotations
import ast
import importlib.abc
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import sys
from hashlib import sha256

CONFIG_SHA = "cbf7bf7715a95bc927082b025b0bb5a0b0bfcc1d23719287542ad0cb08f031b8"
ANCHOR = "            assert a2a_backend in supported_backends, (\n"
INJECTION = '''            if (a2a_backend == "allgather_reducescatter"
                and self.parallel_config.tensor_parallel_size == 1
                and self.parallel_config.data_parallel_size == 4
                and self.parallel_config.enable_expert_parallel
                and not self.parallel_config.enable_eplb
                and current_platform.is_cuda()):
                supported_backends.append("allgather_reducescatter")
'''


def patch_config_source(source):
    if sha256(source.encode()).hexdigest() != CONFIG_SHA:
        raise RuntimeError("Task3 nightly config source changed; rebase first")
    if source.count(ANCHOR) != 1:
        raise RuntimeError("Expected exactly one backend compatibility assertion")
    patched = source.replace(ANCHOR, INJECTION + ANCHOR, 1)
    ast.parse(patched)
    return patched


class _Loader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        return compile(patch_config_source(Path(self.path).read_text()), self.path,
                       "exec", dont_inherit=True)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "vllm.config.vllm":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.origin is None:
            raise RuntimeError("Pinned vLLM config module not found")
        spec.loader = _Loader(fullname, spec.origin)
        return spec


def install():
    if os.environ.get("TASK3_AGRS_ASYNC_NIGHTLY") != "1":
        raise RuntimeError("Explicit TASK3_AGRS_ASYNC_NIGHTLY=1 required")
    if "vllm.config.vllm" in sys.modules:
        raise RuntimeError("Install nightly bootstrap before importing vLLM config")
    finder = _Finder()
    sys.meta_path.insert(0, finder)
    path = Path(__file__).with_name("agrs_async_nightly.py")
    spec = importlib.util.spec_from_file_location("task3_agrs_async_nightly", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    hashes = module.install()
    return {"runtime_sources": hashes, "config_sha256": CONFIG_SHA,
            "eager_dbo_async": True, "graph": "same-stream synchronous fallback"}
