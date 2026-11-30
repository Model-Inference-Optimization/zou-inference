"""Inactive task3 prototype: expose existing SM120 paired-query MQA kernels.

Import is CPU-only and does not install anything. Call install() explicitly in
each fresh worker before attention metadata builders are constructed. This only
changes a capability predicate; it neither replaces kernels nor changes weights.
"""
from __future__ import annotations

import functools
import hashlib
from pathlib import Path
from typing import Any, Callable

EXPECTED_SOURCES = {
    "v1/attention/backends/mla/indexer.py": "aabcb7f2e78b1136072edc87223b0d6e3bbd359b91dda5e1d0c86cba22f98f0e",
    "v1/attention/ops/metadata.py": "5d7c9d8729bc2f1170a52e3f73859b820d8d11856ca2932a72d96c10c1b472a4",
    "third_party/deep_gemm/_C.py": "9d9115aeba89db2ba53e974d025ef584f9b26dfe5ad9338035cda6a1469dcbf7",
    "third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_paged_mqa_logits.cuh": "bbf7f7fb397adaa54bcf16eff299cb340edc380b1f0fe0c2b5a23c604454804e",
    "third_party/deep_gemm/include/deep_gemm/scheduler/sm120_paged_mqa_logits.cuh": "6d11444e533a7adeaacc760eee73841df1198b260b1c71e28cdc0aa240636b89",
}


def eligible_config(config: Any) -> bool:
    """Bound the experiment to the audited official0731 DP4/TP1 FP8 K5 shape."""
    model = config.model_config
    parallel = config.parallel_config
    spec = config.speculative_config
    if model is None or parallel is None:
        return False
    hf = model.hf_config
    return (
        "DeepseekV4ForCausalLM" in getattr(hf, "architectures", ())
        and getattr(hf, "index_head_dim", None) == 128
        and getattr(hf, "index_n_heads", None) == 64
        and getattr(hf, "index_topk", None) == 512
        and getattr(parallel, "tensor_parallel_size", None) == 1
        and getattr(parallel, "data_parallel_size", None) == 4
        and getattr(parallel, "enable_expert_parallel", False)
        and getattr(parallel, "decode_context_parallel_size", None) == 1
        and getattr(parallel, "prefill_context_parallel_size", None) == 1
        and getattr(config.attention_config, "indexer_kv_dtype", None) == "fp8"
        and spec is not None
        and getattr(spec, "method", None) == "dspark"
        and getattr(spec, "num_speculative_tokens", None) == 5
        and not getattr(spec, "enable_adaptive_verification", False)
    )


def patch_capability(module: Any, enabled: Callable[[], bool]) -> Callable[[], bool]:
    """CPU-testable seam. Existing SM100 behavior always takes precedence."""
    original = module._supports_varlen_paged_mqa_logits
    if getattr(original, "_task3_sm120_varlen", False):
        return original

    @functools.wraps(original)
    def supports_varlen() -> bool:
        return original() or enabled()

    supports_varlen._task3_sm120_varlen = True
    module._supports_varlen_paged_mqa_logits = supports_varlen
    return supports_varlen


def verify_sources(vllm_root: Path) -> dict[str, str]:
    actual = {}
    for relative, expected in EXPECTED_SOURCES.items():
        actual[relative] = hashlib.sha256((vllm_root / relative).read_bytes()).hexdigest()
        if actual[relative] != expected:
            raise RuntimeError(f"task3 SM120 varlen source drift: {relative}")
    return actual


def install() -> dict[str, Any]:
    """Explicit worker-only activation. Never call on an already built engine."""
    import vllm
    from vllm.config import get_current_vllm_config
    from vllm.v1.attention.backends.mla import indexer

    root = Path(vllm.__file__).resolve().parent
    hashes = verify_sources(root)
    already_installed = getattr(
        indexer._supports_varlen_paged_mqa_logits, "_task3_sm120_varlen", False
    )

    def enabled() -> bool:
        platform = indexer.current_platform
        if not (platform.is_cuda() and platform.is_device_capability_family(120)
                and indexer.has_deep_gemm()):
            return False
        # Queries before a worker's construction context must retain stock
        # behavior. Builders in the selected model context opt in explicitly.
        try:
            config = get_current_vllm_config()
        except (AssertionError, RuntimeError):
            return False
        return eligible_config(config)

    patch_capability(indexer, enabled)
    return {
        "installed": True,
        "already_installed": already_installed,
        "mechanism": "SM120 varlen indices enable two-query KV atoms",
        "source_hashes": hashes,
        "gpu_correctness_validated": False,
        "performance_validated": False,
    }
