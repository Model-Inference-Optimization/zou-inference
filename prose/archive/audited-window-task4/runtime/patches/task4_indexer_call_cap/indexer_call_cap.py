"""Opt-in task4 sparse-indexer dense-logits call cap.

Importing this module is CPU-safe and has no side effects. ``install`` is
intended for a future task4 process-local bootstrap after vLLM has loaded its
configuration, before metadata creation or compilation.
"""

from __future__ import annotations

import hashlib
import importlib
import os
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

CAP_BYTES = 256 * 1024 * 1024
ROW_ALIGNMENT_COLUMNS = 256
FP32_ITEMSIZE = 4
SOURCE_PINS = {
    "vllm.v1.attention.backends.mla.indexer":
    "143db09911bc6761a8eed27a81c8b222b0a6aca348ebd292da15f37e459f93fe",
    "vllm.model_executor.layers.sparse_attn_indexer":
    "a94f115e837a16fbaaeb67ea79157a55d49d50b7f54a0ed0048a556ad02af340",
}
OFFICIAL_MODEL = "/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731"

_installed = False
_original: Callable[..., int] | None = None
_patched: Callable[..., int] | None = None


def aligned_key_columns(max_seqlen_k: int) -> int:
    """Return the FP32 dense-logits row width for the SM120 stride contract."""
    key_columns = max(1, int(max_seqlen_k))
    return ((key_columns + ROW_ALIGNMENT_COLUMNS - 1) // ROW_ALIGNMENT_COLUMNS) * ROW_ALIGNMENT_COLUMNS


def capped_rows(
    max_seqlen_k: int,
    max_logits_bytes: int | None = None,
) -> int:
    """Compute rows under the fixed cap using aligned FP32 row bytes."""
    requested = CAP_BYTES if max_logits_bytes is None else int(max_logits_bytes)
    effective = min(requested, CAP_BYTES)
    rows = max(1, effective // (FP32_ITEMSIZE * aligned_key_columns(max_seqlen_k)))
    # Actual SM120 DeepGEMM storage pads M to a multiple of two. Keeping
    # multirow calls even prevents an odd final row from exceeding the budget.
    return (rows // 2) * 2 if rows >= 2 else 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_source_pin(module: ModuleType, expected_sha256: str) -> None:
    """Fail closed if an upstream module is not the audited source revision."""
    path_value = getattr(module, "__file__", None)
    if not path_value:
        raise RuntimeError(f"task4 indexer cap: {module.__name__} has no source file")
    actual = _sha256(Path(path_value))
    if actual != expected_sha256:
        raise RuntimeError(
            "task4 indexer cap: source pin mismatch for "
            f"{module.__name__}: expected {expected_sha256}, got {actual}"
        )


def _validate_contract() -> dict[str, Any]:
    """Validate the narrow first qualification contract from live vLLM APIs."""
    if os.environ.get("TASK4_RUNTIME") != "1":
        raise RuntimeError("task4 indexer cap: requires TASK4_RUNTIME=1")
    try:
        from vllm.config import get_current_vllm_config_or_none
        from vllm.platforms import current_platform
    except Exception as exc:
        raise RuntimeError(
            "task4 indexer cap: vLLM runtime APIs are unavailable; "
            "install after vLLM worker configuration"
        ) from exc

    if not current_platform.is_cuda():
        raise RuntimeError("task4 indexer cap: requires CUDA SM120")
    if not current_platform.is_device_capability_family(120):
        raise RuntimeError("task4 indexer cap: requires an SM120-family device")

    config = get_current_vllm_config_or_none()
    if config is None:
        raise RuntimeError(
            "task4 indexer cap: current vLLM config is unavailable; "
            "install before metadata creation but after config initialization"
        )
    model_config = config.model_config
    hf_config = getattr(model_config, "hf_config", None)
    hf_text_config = getattr(model_config, "hf_text_config", None)
    model_type = getattr(hf_config, "model_type", None) or getattr(
        hf_text_config, "model_type", None
    )
    if str(model_type).lower() != "deepseek_v4":
        raise RuntimeError(
            "task4 indexer cap: supported model is DeepSeek-V4 "
            f"(model_type={model_type!r})"
        )
    if str(getattr(model_config, "model", "")).rstrip("/") != OFFICIAL_MODEL:
        raise RuntimeError("task4 indexer cap: requires the official task4 model path")
    shape = tuple(getattr(hf_text_config, key, None) for key in (
        "index_n_heads", "index_head_dim", "index_topk"
    ))
    if shape != (64, 128, 512) or getattr(hf_text_config, "index_kpool", 1) not in (None, 1):
        raise RuntimeError(
            "task4 indexer cap: requires official indexer shape (64, 128, 512) "
            f"without key pooling (got {shape!r})"
        )

    parallel = config.parallel_config
    dcp = int(getattr(parallel, "decode_context_parallel_size", 1))
    pcp = int(getattr(parallel, "prefill_context_parallel_size", 1))
    if dcp != 1 or pcp != 1:
        raise RuntimeError(
            "task4 indexer cap: requires DCP=1 and non-PCP "
            f"(got dcp={dcp}, pcp={pcp})"
        )

    attention = config.attention_config
    resolved_dtype = attention.resolve_indexer_logits_dtype("float32")
    dtype_name = str(resolved_dtype).lower().replace("torch.", "")
    if dtype_name not in {"float32", "fp32"}:
        raise RuntimeError(
            "task4 indexer cap: requires FP32 indexer logits "
            f"(got {resolved_dtype!r})"
        )
    if getattr(attention, "indexer_kv_dtype", None) != "fp8":
        raise RuntimeError("task4 indexer cap: requires the task4 FP8 indexer cache")
    return {
        "model_type": model_type,
        "dcp_world_size": dcp,
        "pcp_world_size": pcp,
        "logits_dtype": dtype_name,
        "cap_bytes": CAP_BYTES,
    }


def install(*, force: bool = False) -> dict[str, Any]:
    """Install the cap into both audited ``dense_logits_rows`` references."""
    global _installed, _original, _patched
    if not force and os.environ.get("TASK4_INDEXER_CALL_CAP") != "1":
        return {"active": False, "reason": "opt-in-disabled", "cap_bytes": CAP_BYTES}
    if _installed:
        for name in SOURCE_PINS:
            module = importlib.import_module(name)
            if getattr(module, "dense_logits_rows", None) is not _patched:
                raise RuntimeError(
                    "task4 indexer cap: patched reference changed after install: " + name
                )
        return {"active": True, "reason": "already-installed", "cap_bytes": CAP_BYTES}

    contract = _validate_contract()
    mla = importlib.import_module("vllm.v1.attention.backends.mla.indexer")
    sparse = importlib.import_module("vllm.model_executor.layers.sparse_attn_indexer")
    verify_source_pin(mla, SOURCE_PINS["vllm.v1.attention.backends.mla.indexer"])
    verify_source_pin(sparse, SOURCE_PINS["vllm.model_executor.layers.sparse_attn_indexer"])
    upstream_budget = mla.envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
    if upstream_budget != 512 * 1024 * 1024:
        raise RuntimeError(
            "task4 indexer cap: keep VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512 "
            "for the profiling reserve"
        )
    original = getattr(mla, "dense_logits_rows", None)
    if not callable(original) or getattr(sparse, "dense_logits_rows", None) is not original:
        raise RuntimeError(
            "task4 indexer cap: expected shared dense_logits_rows definition/import "
            "before patching"
        )

    def patched(max_seqlen_k: int, max_logits_bytes: int | None = None) -> int:
        requested = upstream_budget if max_logits_bytes is None else max_logits_bytes
        return capped_rows(max_seqlen_k, requested)

    _original = original
    _patched = patched
    mla.dense_logits_rows = patched
    sparse.dense_logits_rows = patched
    _installed = True
    return {
        "active": True,
        "reason": "installed",
        "cap_bytes": CAP_BYTES,
        "patched_modules": [mla.__name__, sparse.__name__],
        "contract": contract,
    }


def uninstall_for_tests() -> None:
    """Restore module references for isolated CPU tests or a fresh worker."""
    global _installed, _original, _patched
    if _installed and _original is not None:
        mla = importlib.import_module("vllm.v1.attention.backends.mla.indexer")
        sparse = importlib.import_module("vllm.model_executor.layers.sparse_attn_indexer")
        mla.dense_logits_rows = _original
        sparse.dense_logits_rows = _original
    _installed = False
    _original = None
    _patched = None


__all__ = [
    "CAP_BYTES",
    "SOURCE_PINS",
    "aligned_key_columns",
    "capped_rows",
    "install",
    "uninstall_for_tests",
    "verify_source_pin",
]
