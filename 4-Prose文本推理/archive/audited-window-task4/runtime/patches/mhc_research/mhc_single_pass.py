# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Task3 opt-in adaptation of the upstream mHC single-pass configuration.

Upstream: yhfgyyf/vllm-deepseek-v4-sm89, commit
e9bb00a28e433a3b80b81f80ea4de45822d88e20, tilelang_kernels.py:65-115,1733-1743.
Local changes: deferred loading, exact source guard, official V4 hc_mult=4 scope,
and opt-in activation. Kernel/dispatch/launch implementations remain unchanged.
Import and disabled install() do not import torch/vLLM or touch CUDA.
"""
from __future__ import annotations

from functools import cache
from hashlib import sha256
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import sys

TARGET = "vllm.model_executor.kernels.mhc.tilelang_kernels"
SOURCE_SHA256 = "61a384a091344d8207a04b2b7c74d30a81626eec4c068cf1dd034699cbfc34b5"
UPSTREAM_COMMIT = "e9bb00a28e433a3b80b81f80ea4de45822d88e20"
ENV_FLAG = "TASK3_MHC_SINGLE_PASS"
_finder = None


def select_config(original, num_tokens, hidden_size, hc_mult, supported):
    """Keep all existing decisions outside the audited official-model shape."""
    if 1 <= num_tokens <= 4 and hidden_size == 4096 and hc_mult == 4 and supported():
        return (2, 16, 256)
    return original(num_tokens, hidden_size, hc_mult)


def representative_tokens(config_fn, compile_key, max_tokens=32):
    expected = (compile_key.tile_n, compile_key.n_splits, compile_key.n_thr)
    for num_tokens in range(1, max_tokens + 1):
        if config_fn(num_tokens, compile_key.hidden_size, compile_key.hc_mult) == expected:
            return num_tokens
    raise ValueError(f"mHC warmup key has no matching runtime shape: {compile_key!r}")


def _patch_module(module):
    if getattr(module, "_task3_mhc_single_pass", None) is not None:
        raise RuntimeError("mHC module is already patched")
    original = module.mhc_fused_post_pre_split_config
    old_warmup = module.MhcFusedTileLangKernel.warmup_inputs
    if original.__module__ != TARGET or old_warmup.__module__ != TARGET:
        raise RuntimeError("mHC configuration or warmup already replaced by another overlay")

    @cache
    def supported():
        platform = module.current_platform
        return platform.is_cuda() and platform.has_device_capability(100)

    def config(num_tokens, hidden_size, hc_mult):
        return select_config(original, num_tokens, hidden_size, hc_mult, supported)

    def warmup_inputs(self, compile_key):
        hidden_size, hc_mult = compile_key.hidden_size, compile_key.hc_mult
        num_tokens = representative_tokens(
            module.mhc_fused_post_pre_split_config, compile_key,
            module._FUSED_POST_PRE_MAX_TOKENS,
        )
        hc_mult3 = hc_mult * (2 + hc_mult)
        tensor = module.make_tilelang_warmup_tensor
        return dict(
            comb_mix=tensor(module.torch.float32, num_tokens, hc_mult, hc_mult),
            residual_in=tensor(module.torch.bfloat16, num_tokens, hc_mult, hidden_size),
            post_mix=tensor(module.torch.float32, num_tokens, hc_mult),
            x_in=tensor(module.torch.bfloat16, num_tokens, hidden_size),
            weight_t=tensor(module.torch.float32, hc_mult3, hc_mult, hidden_size),
            hc_mult=hc_mult, hidden_size=hidden_size, hc_mult3=hc_mult3,
        )

    module._task3_mhc_original_config = original
    module._task3_mhc_original_warmup_inputs = old_warmup
    module.mhc_fused_post_pre_split_config = config
    module.MhcFusedTileLangKernel.warmup_inputs = warmup_inputs
    module._task3_mhc_single_pass = {
        "base_source_sha256": SOURCE_SHA256,
        "overlay_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "upstream_commit": UPSTREAM_COMMIT,
        "shape": {"hidden_size": 4096, "hc_mult": 4, "tokens": [1, 2, 3, 4]},
    }


class _LazyLoader(importlib.abc.Loader):
    def __init__(self, wrapped, origin):
        self.wrapped = wrapped
        self.origin = origin

    def create_module(self, spec):
        return self.wrapped.create_module(spec)

    def exec_module(self, module):
        actual = sha256(Path(self.origin).read_bytes()).hexdigest()
        if actual != SOURCE_SHA256:
            raise RuntimeError(f"task3 mHC source changed: {actual}; expected {SOURCE_SHA256}")
        self.wrapped.exec_module(module)
        _patch_module(module)


class _DeferredFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        if target is not None:
            raise RuntimeError("mHC reload is unsupported with a process-local overlay")
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None or spec.origin is None:
            raise ImportError(f"cannot locate pinned mHC module: {TARGET}")
        spec.loader = _LazyLoader(spec.loader, spec.origin)
        return spec


def install(*, enabled=None):
    """Register deferred patching only when enabled=True or the env flag is 1.

    Call before the target module is imported, before warmup/graph capture.
    The returned 'pending_import' state is not GPU validation or a speed result.
    """
    global _finder
    if enabled is None:
        enabled = os.environ.get(ENV_FLAG) == "1"
    if not enabled:
        if _finder is not None:
            raise RuntimeError("cannot disable mHC in-place; start a fresh baseline process")
        return {"state": "disabled", "enabled": False}
    loaded = sys.modules.get(TARGET)
    if loaded is not None:
        if _finder is not None and getattr(loaded, "_task3_mhc_single_pass", None):
            return {"state": "applied", "enabled": True, **loaded._task3_mhc_single_pass}
        raise RuntimeError("install mHC overlay before importing its module; refusing a late patch")
    if _finder is None:
        _finder = _DeferredFinder()
        sys.meta_path.insert(0, _finder)
    return {"state": "pending_import", "enabled": True, "base_source_sha256": SOURCE_SHA256}
