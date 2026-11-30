"""Capability gate for composing task3 nightly AgRs and source-FP8 adapters.

This module does not implement another transport. It validates that the
source-FP8 bridge is attached to the already installed nightly AgRs
prepare/finalize adapter, and refuses graph/DBO combinations outside the
adapter's event and workspace contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Capability:
    async_prepare_finalize: bool
    dbo: bool
    graph_mode: str
    transport: str
    fp8_dispatch: bool
    bf16_combine: bool


def validate_contract(
    *,
    overlay_installed: bool,
    fp8_entry_installed: bool,
    fp8_experts_registered: bool,
    nightly_prepare_active: bool,
    nightly_finalize_active: bool,
    dbo_enabled: bool,
    graph_mode: str,
) -> Capability:
    """Pure capability checks shared by runtime install and CPU tests."""
    if not overlay_installed:
        raise RuntimeError("nightly AgRs transport must be installed first")
    if not fp8_entry_installed or not fp8_experts_registered:
        raise RuntimeError("source-FP8 entry and expert class must be installed first")
    if not nightly_prepare_active or not nightly_finalize_active:
        raise RuntimeError("FP8 bridge requires the qualified nightly async prepare/finalize")
    mode = graph_mode.upper()
    if mode not in {"NONE", "FULL", "FULL_AND_PIECEWISE"}:
        raise ValueError(f"unsupported CUDA graph mode: {graph_mode}")
    if dbo_enabled and mode == "FULL_AND_PIECEWISE":
        raise RuntimeError("DBO requires FULL-only CUDA Graph capture; PIECEWISE is unsupported")
    return Capability(
        async_prepare_finalize=True,
        dbo=True,
        graph_mode=mode,
        transport="AgRs all-gather/reduce-scatter",
        fp8_dispatch=True,
        bf16_combine=True,
    )


def install(overlay: Any, bridge: Any) -> dict[str, Any]:
    """Install the existing FP8 bridge after validating live adapter identity.

    Call after task3's nightly AgRs bootstrap and FP8 entry have both installed.
    The mainline sitecustomize remains untouched; this is an explicit opt-in.
    """
    import os
    import sys

    if os.environ.get("TASK3_AGRS_ASYNC_NIGHTLY") != "1":
        raise RuntimeError("TASK3_AGRS_ASYNC_NIGHTLY=1 is required")
    if os.environ.get("TASK3_AGRS_FP8_RESEARCH") != "1":
        raise RuntimeError("TASK3_AGRS_FP8_RESEARCH=1 is required")
    if os.environ.get("TASK3_AGRS_FP8_ASYNC_BRIDGE") != "1":
        raise RuntimeError("TASK3_AGRS_FP8_ASYNC_BRIDGE=1 is required")
    if os.environ.get("TASK3_ENABLE_AGRS_ASYNC") == "1":
        raise RuntimeError("legacy AgRs overlay cannot be combined with nightly AgRs")

    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep

    cls = naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular
    entry = sys.modules.get(cls.prepare.__module__)
    if entry is None:
        raise RuntimeError("installed FP8 prepare module is missing")
    cfg = get_current_vllm_config()
    graph_mode = cfg.compilation_config.cudagraph_mode.name
    dbo_enabled = bool(cfg.parallel_config.enable_dbo) or overlay._B.ub.dbo_enabled()
    validate_contract(
        overlay_installed=bool(overlay._INSTALLED),
        fp8_entry_installed=bool(getattr(entry, "_INSTALLED", False)),
        fp8_experts_registered=bool(
            getattr(getattr(entry, "_EXPERTS", None), "_task3_agrs_fp8", False)
        ),
        nightly_prepare_active=cls.prepare_async is overlay._prepare_async,
        nightly_finalize_active=cls.finalize_async is overlay._finalize_async,
        dbo_enabled=dbo_enabled,
        graph_mode=graph_mode,
    )
    result = bridge.install(overlay)
    if not getattr(cls.prepare_async, "_task3_fp8_async_bridge", False):
        raise RuntimeError("FP8 bridge did not install its async prepare")
    if cls.finalize_async is not overlay._finalize_async:
        raise RuntimeError("FP8 bridge unexpectedly replaced async finalize")
    return {
        **result,
        "capability": {
            "async_prepare_finalize": True,
            "dbo": True,
            "graph_mode": graph_mode,
            "transport": "AgRs all-gather/reduce-scatter",
            "fp8_dispatch": True,
            "bf16_combine": True,
        },
    }
