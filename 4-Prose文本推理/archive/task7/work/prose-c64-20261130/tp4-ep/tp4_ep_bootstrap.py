"""Source-pinned opt-in installer; imports no CUDA framework until vLLM does."""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import sys


TARGET = "vllm.model_executor.layers.fused_moe.b12x"
RUNTIME = Path("/home/zoujiarui/aiinfra/task7/runtime/vllm-0.34.0-managed/lib/python3.12/site-packages")
PINS = {
    "vllm/model_executor/layers/fused_moe/b12x.py": "ad14c7eb3a9c83161de6b4e568085e6e7acc1a5dcc9b01e502bd66a1f8bd2a40",
    "vllm/model_executor/layers/fused_moe/config.py": "5cef7f9dfc8020a1822f5f6c5f0694659bc48d2e62e622e4d431f7b3745279f3",
    "vllm/model_executor/layers/fused_moe/prepare_finalize/no_dp_ep.py": "b9c6f59fadafd389599045083abb2729de6d6b0e52d7f4c8240c736436001163",
    "vllm/model_executor/layers/fused_moe/all2all_utils.py": "27c43d4b063c925cb29d3cc373b9c6397a30a705cd347d1d70221017a000e8de",
    "vllm/model_executor/layers/fused_moe/runner/moe_runner.py": "d5172e7973de8ac9d57af11c59c6c856748b9303e716236d06465e2a71a5dcd9",
    "vllm/model_executor/layers/fused_moe/expert_map_manager.py": "c00b240b4ff48894f653a24c3a24c14cb72ed45b6292c1e975077fa4c02de382",
    "vllm/model_executor/layers/fused_moe/routed_experts.py": "bc9875385ee6c39fb80ead5c19b1ffb8f72f739c8d692cd1b1703c1e7c5fb1b6",
    "vllm/models/deepseek_v4/nvidia/model.py": "38ec5686051722ddf3741cfdb720d009165174a8387d0e4902e67602b69bf799",
    "vllm/model_executor/layers/fused_moe/modular_kernel.py": "06e56aab1719285ae2dd70fd78ea7834a8790f608c464672a314cb138ba2c227",
    "vllm/distributed/device_communicators/all2all.py": "ec8d15ebb35569b9f3fff341ff1be88363ee69587227aa6e115f0eef9ecfdadf",
    "flashinfer/experimental/b12x/moe/fused_moe/_compat.py": "0cd3beafc6e283290ebe3c953f02af84ff4334fa8351333a7a96ff38c2a77d50",
    "flashinfer/experimental/b12x/moe/fused_moe/_impl.py": "8329746c3eb8b4de751e256d4a8a2a5ede7a2e11be58659080a1d1103ea24d3c",
    "b12x/__init__.py": "3123655c56fc9ef44adb0db1863dea3b7d6119bbf893503a432f7b45b883df93",
}


def validate_sources(runtime: Path = RUNTIME) -> None:
    for relative, expected in PINS.items():
        actual = hashlib.sha256((runtime / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Prose TP4 EP source mismatch: {relative}")


def _install_adapter() -> None:
    import tp4_ep_adapter
    import tp4_ep_warmup

    tp4_ep_adapter.install()
    tp4_ep_warmup.install()


class _Loader(importlib.abc.Loader):
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        return self.loader.create_module(spec) if hasattr(self.loader, "create_module") else None

    def exec_module(self, module):
        self.loader.exec_module(module)
        _install_adapter()


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            raise ImportError("Cannot locate pinned vLLM B12X source")
        if Path(spec.origin).resolve() != (RUNTIME / "vllm/model_executor/layers/fused_moe/b12x.py").resolve():
            raise RuntimeError("Prose TP4 EP was asked to patch a different runtime")
        spec.loader = _Loader(spec.loader)
        return spec


def install() -> None:
    if os.environ.get("PROSE_ENABLE_B12X_TP4_EP") != "1":
        raise RuntimeError("Explicit PROSE_ENABLE_B12X_TP4_EP=1 required")
    validate_sources()
    if TARGET in sys.modules:
        raise RuntimeError("Prose TP4 EP bootstrap must run before vLLM B12X import")
    if not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
