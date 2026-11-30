"""Inactive task3 candidate for SM120, B12X EP-off DP4, and DSpark K3.

This exposes the existing SM120 varlen paged-MQA kernel. It does not change
CUDA code, the native next_n gate, weights, launch scripts, or shared runtime.
"""
from __future__ import annotations

import functools
import hashlib
from pathlib import Path
from typing import Any, Callable


ZERO_QUERY_PATCH_MARKER = "TASK3_SM120_VARLEN_B12X_EP0_K3_ZERO_QUERY"
PATCH_BASE_INDEXER_SHA256 = (
    "aabcb7f2e78b1136072edc87223b0d6e3bbd359b91dda5e1d0c86cba22f98f0e"
)

EXPECTED_UNMODIFIED_SOURCES = {
    "utils/deep_gemm.py": "3fae19d459c220d36eb00f1f4818c07fdfe28c0056c5a48dbee9e907a74b0bc8",
    "model_executor/layers/indexer_topk.py": "4dc91f83043c659304e0f0808bd9082574f919361b0b12f7c87fef5e261469bb",
    "v1/attention/ops/metadata.py": "5d7c9d8729bc2f1170a52e3f73859b820d8d11856ca2932a72d96c10c1b472a4",
    "third_party/deep_gemm/_C.py": "9d9115aeba89db2ba53e974d025ef584f9b26dfe5ad9338035cda6a1469dcbf7",
    "third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_paged_mqa_logits.cuh": "bbf7f7fb397adaa54bcf16eff299cb340edc380b1f0fe0c2b5a23c604454804e",
    "third_party/deep_gemm/include/deep_gemm/scheduler/sm120_paged_mqa_logits.cuh": "6d11444e533a7adeaacc760eee73841df1198b260b1c71e28cdc0aa240636b89",
}

SOURCE_BEFORE = (
    "            decode_indices = None\n"
    "            if self.supports_varlen:\n"
)
SOURCE_AFTER = (
    "            decode_indices = None\n"
    "            if self.supports_varlen and num_decode_tokens == 0:\n"
    "                # TASK3_SM120_VARLEN_B12X_EP0_K3_ZERO_QUERY\n"
    "                # Match the one-row dummy Q used by sparse_attn_indexer.\n"
    "                seq_lens = self.decode_seq_lens_buffer[:1]\n"
    "                seq_lens.zero_()\n"
    "                block_table = self.expanded_block_table_buffer[:1]\n"
    "                block_table.zero_()\n"
    "                decode_lens = self.decode_lens_buffer[:1]\n"
    "                decode_lens.fill_(1)\n"
    "                decode_indices = self.decode_indices_buffer[:1]\n"
    "                decode_indices.fill_(num_decodes)\n"
    "                requires_padding = False\n"
    "            elif self.supports_varlen:\n"
)


def eligible_config(config: Any) -> bool:
    """Restrict opt-in to the requested official V4 Flash execution shape."""
    model = config.model_config
    parallel = config.parallel_config
    spec = config.speculative_config
    if model is None or parallel is None or spec is None:
        return False
    hf = model.hf_config
    return (
        "DeepseekV4ForCausalLM" in getattr(hf, "architectures", ())
        and getattr(hf, "index_head_dim", None) == 128
        and getattr(hf, "index_n_heads", None) == 64
        and getattr(hf, "index_topk", None) == 512
        and getattr(parallel, "tensor_parallel_size", None) == 1
        and getattr(parallel, "data_parallel_size", None) == 4
        and getattr(parallel, "enable_expert_parallel", None) is False
        and getattr(parallel, "decode_context_parallel_size", None) == 1
        and getattr(parallel, "prefill_context_parallel_size", None) == 1
        and getattr(config.attention_config, "indexer_kv_dtype", None) == "fp8"
        and getattr(spec, "method", None) == "dspark"
        and getattr(spec, "num_speculative_tokens", None) == 3
        and not getattr(spec, "enable_adaptive_verification", False)
    )


def patch_indexer_source(source: str, *, verify_base_hash: bool = True) -> str:
    """Return an in-memory source patch; never writes to an installed runtime."""
    if ZERO_QUERY_PATCH_MARKER in source:
        return source
    if verify_base_hash:
        digest = hashlib.sha256(source.encode()).hexdigest()
        if digest != PATCH_BASE_INDEXER_SHA256:
            raise RuntimeError("vLLM indexer source does not match the audited 0.32 base")
    if source.count(SOURCE_BEFORE) != 1:
        raise RuntimeError("expected one audited varlen branch in vLLM indexer.py")
    return source.replace(SOURCE_BEFORE, SOURCE_AFTER, 1)


def plan_k3_rows(
    query_lens: list[int],
    sequence_lens: list[int],
    *,
    padded_rows: int | None = None,
    next_n: int = 4,
    compression_ratio: int = 4,
) -> dict[str, Any]:
    """CPU contract for flattened K3 rows and existing SM120 varlen pairing."""
    if next_n != 4:
        raise ValueError("this candidate is scoped to K3 (next_n=4)")
    if len(query_lens) != len(sequence_lens):
        raise ValueError("query_lens and sequence_lens must have equal length")
    if compression_ratio <= 0:
        raise ValueError("compression_ratio must be positive")
    num_reqs = len(query_lens)
    if any(q < 0 or q > next_n for q in query_lens):
        raise ValueError("a K3 request must have 0..4 actual query rows")
    if any(s < q for s, q in zip(sequence_lens, query_lens)):
        raise ValueError("sequence length cannot be shorter than query length")

    rows: list[dict[str, Any]] = []
    for owner, (query_len, seq_len) in enumerate(zip(query_lens, sequence_lens)):
        start = seq_len - query_len
        for offset in range(query_len):
            rows.append(
                {
                    "owner": owner,
                    "context_len": (start + offset + 1) // compression_ratio,
                    "padding": False,
                }
            )

    real_rows = len(rows)
    if real_rows == 0:
        owner = num_reqs
        rows = [{"owner": owner, "context_len": 0, "padding": True}]
        return {
            "route": "zero_query_dummy",
            "next_n": next_n,
            "real_rows": 0,
            "rows": rows,
            "atoms": [
                {
                    "start": 0,
                    "width": 1,
                    "owner": owner,
                    "kernel_context_len": 0,
                }
            ],
            "topk_row_ends": [0],
        }

    target_rows = real_rows if padded_rows is None else padded_rows
    if target_rows < real_rows:
        raise ValueError("padded_rows cannot be smaller than real query rows")
    for pad_idx in range(target_rows - real_rows):
        rows.append(
            {
                "owner": num_reqs + pad_idx,
                "context_len": 0,
                "padding": True,
            }
        )

    atoms: list[dict[str, int]] = []
    cursor = 0
    while cursor < len(rows):
        row = rows[cursor]
        paired = (
            not row["padding"]
            and cursor + 1 < real_rows
            and rows[cursor + 1]["owner"] == row["owner"]
        )
        width = 2 if paired else 1
        if paired and rows[cursor + 1]["context_len"] < row["context_len"]:
            raise ValueError("causal context lengths must be nondecreasing per request")
        atoms.append(
            {
                "start": cursor,
                "width": width,
                "owner": row["owner"],
                "kernel_context_len": rows[cursor + width - 1]["context_len"],
            }
        )
        cursor += width

    return {
        "route": "sm120_varlen_next_n1",
        "next_n": next_n,
        "real_rows": real_rows,
        "rows": rows,
        "atoms": atoms,
        "topk_row_ends": [row["context_len"] for row in rows],
    }


def zero_query_shape(num_decode_reqs: int, block_table_width: int) -> dict[str, Any]:
    """Expected metadata paired with vLLM's existing one-row dummy Q path."""
    if num_decode_reqs <= 0 or block_table_width <= 0:
        raise ValueError("zero-query decode requires a nonempty request/table shape")
    return {
        "actual_decode_tokens": 0,
        "q_shape": (1, 1, 64, 128),
        "seq_lens_shape": (1, 1),
        "seq_lens": [[0]],
        "block_table_shape": (1, block_table_width),
        "block_table": [[0] * block_table_width],
        "decode_lens": [1],
        "indices": [num_decode_reqs],
        "topk_row_ends": [0],
        "kernel_has_kv_work": False,
    }


def patch_capability(module: Any, enabled: Callable[[], bool]) -> Callable[[], bool]:
    """Preserve stock SM100 dispatch and idempotently add the guarded SM120 path."""
    original = module._supports_varlen_paged_mqa_logits
    if getattr(original, "_task3_b12x_ep0_k3_varlen", False):
        return original

    @functools.wraps(original)
    def supports_varlen() -> bool:
        return original() or enabled()

    supports_varlen._task3_b12x_ep0_k3_varlen = True
    module._supports_varlen_paged_mqa_logits = supports_varlen
    return supports_varlen


def verify_sources(vllm_root: Path) -> dict[str, str]:
    actual: dict[str, str] = {}
    for relative, expected in EXPECTED_UNMODIFIED_SOURCES.items():
        digest = hashlib.sha256((vllm_root / relative).read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError(f"task3 B12X K3 source drift: {relative}")
        actual[relative] = digest

    indexer_source = (vllm_root / "v1/attention/backends/mla/indexer.py").read_text()
    if ZERO_QUERY_PATCH_MARKER not in indexer_source:
        raise RuntimeError("required zero-query source patch is absent")
    actual["v1/attention/backends/mla/indexer.py"] = hashlib.sha256(
        indexer_source.encode()
    ).hexdigest()
    return actual


def install() -> dict[str, Any]:
    """Explicit worker-time opt-in; requires the companion source patch first."""
    import vllm
    from vllm.config import get_current_vllm_config
    from vllm.v1.attention.backends.mla import indexer

    root = Path(vllm.__file__).resolve().parent
    hashes = verify_sources(root)

    def enabled() -> bool:
        platform = indexer.current_platform
        if not (
            platform.is_cuda()
            and platform.is_device_capability_family(120)
            and indexer.has_deep_gemm()
        ):
            return False
        try:
            config = get_current_vllm_config()
        except (AssertionError, RuntimeError):
            return False
        return eligible_config(config)

    already_installed = getattr(
        indexer._supports_varlen_paged_mqa_logits,
        "_task3_b12x_ep0_k3_varlen",
        False,
    )
    patch_capability(indexer, enabled)
    return {
        "installed": True,
        "already_installed": already_installed,
        "mechanism": "existing SM120 varlen kernel; K3 remains flattened to next_n=1 rows",
        "zero_query": "one dummy row, unique owner sentinel, context length zero",
        "source_hashes": hashes,
        "gpu_correctness_validated": False,
        "performance_validated": False,
    }
