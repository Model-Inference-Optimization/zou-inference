"""N=64 -> N=128 zero-padded weights_proj for DeepseekV4Indexer.

Target: vllm.models.deepseek_v4.attention.DeepseekV4Indexer.weights_proj
        (ReplicatedLinear, out_features = index_n_heads = 64, quant_config=None)

Microbench (GPU4, M=6, K=4096, bf16 F.linear):
        N=64  -> 35.2 us
        N=128 -> 15.2 us   (2.3x faster; tile/mma alignment)

The indexer weights_proj runs on aux stream 1 in _run_parallel_input_projections
(attention.py:706-718).  We keep the original ReplicatedLinear module (so weight
loading is untouched) and lazily replace its forward on first call with a
zero-padded N=128 GEMM whose output is sliced back to N=64.

Loaded through PYTHONPATH before vLLM imports the target module.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

import torch
import torch.nn.functional as F

_PAD_TO = 128


def _wrap_weights_proj(module) -> None:
    orig_forward = module.forward
    n_out = int(module.weight.shape[0])

    def padded_forward(x):
        weight = module.weight
        if not hasattr(module, "_pad_weight"):
            padded = torch.zeros(
                _PAD_TO, weight.shape[1], dtype=weight.dtype, device=weight.device
            )
            padded[:n_out].copy_(weight.detach())
            module._pad_weight = padded
        out = F.linear(x, module._pad_weight)
        return out[:, :n_out], None

    padded_forward.__wrapped__ = orig_forward
    module.forward = padded_forward


def _patch_attention(module) -> None:
    indexer_cls = module.DeepseekV4Indexer
    orig_init = indexer_cls.__init__

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        wp = self.weights_proj
        n_out = int(wp.weight.shape[0])
        if n_out < _PAD_TO:
            _wrap_weights_proj(wp)
            print(
                f"[n128pad] wrapped weights_proj out={n_out} pad={_PAD_TO} "
                f"prefix={self.prefix}",
                flush=True,
            )

    indexer_cls.__init__ = patched_init


_PATCHERS = {
    "vllm.models.deepseek_v4.attention": _patch_attention,
}


class _PatchLoader(importlib.abc.Loader):
    def __init__(self, fullname, parent_path):
        self.fullname = fullname
        self.parent_path = parent_path

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        real_spec = importlib.machinery.PathFinder.find_spec(
            self.fullname, path=self.parent_path
        )
        if real_spec is None or real_spec.loader is None:
            raise ImportError(f"n128pad: cannot locate {self.fullname}")
        real_spec.loader.exec_module(module)
        _PATCHERS[self.fullname](module)


class _PatchFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname in _PATCHERS:
            return importlib.util.spec_from_loader(
                fullname, _PatchLoader(fullname, path)
            )
        return None


def _install():
    if not any(isinstance(f, _PatchFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _PatchFinder())


_install()
