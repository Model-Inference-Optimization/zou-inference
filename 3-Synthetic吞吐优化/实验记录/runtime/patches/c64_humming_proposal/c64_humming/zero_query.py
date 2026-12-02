# SPDX-License-Identifier: Apache-2.0
"""Task3 nightly be47189f3 SM120 sparse-attention zero-query correction.

Import is inert. Call install() in a new worker before constructing the model.
Rebased against nightly sparse_swa builder token extents: num_prefill_tokens
is the prefill query span after the decode prefix, not a request count.
Request counts and cache metadata are preserved; only query token ranges decide
whether attention work exists. Padded output rows are explicitly initialized.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

SOURCE_SHA256 = "6db441e2e26f5ee03d07c596c2770df5106bd48de12b691a98bde5be9081c8a3"
_installed = False


def forward_sparse_nonempty(
    self, q, output, flashmla_metadata, swa_metadata,
    self_kv_cache, swa_kv_cache, swa_only,
):
    decode_tokens = swa_metadata.num_decode_tokens
    prefill_tokens = swa_metadata.num_prefill_tokens
    total = decode_tokens + prefill_tokens
    if decode_tokens < 0 or prefill_tokens < 0 or total > q.shape[0]:
        raise ValueError("SM120 sparse token counts exceed the query extent")
    if output.shape[0] != q.shape[0]:
        raise ValueError("SM120 sparse output/query token extents differ")
    if decode_tokens > 0 and swa_metadata.num_decodes <= 0:
        raise ValueError("SM120 decode tokens have no decode requests")
    if prefill_tokens > 0 and swa_metadata.num_prefills <= 0:
        raise ValueError("SM120 prefill tokens have no prefill requests")

    # Eager DBO executes DP-padded model inputs with unpadded attention counts.
    # A trailing microbatch may contain no queries at all but still participates
    # in the model's EP collectives. Never leave its attention output undefined.
    # FULL graph metadata uses its static padded token extent, so this does not
    # introduce a host decision based on device-side adaptive query lengths.
    if total < output.shape[0]:
        output[total:].zero_()

    if prefill_tokens > 0:
        self._forward_prefill(
            q=q[decode_tokens:total],
            compressed_k_cache=self_kv_cache,
            swa_k_cache=swa_kv_cache,
            output=output[decode_tokens:total],
            attn_metadata=flashmla_metadata,
            swa_metadata=swa_metadata,
        )
    if decode_tokens > 0:
        self._forward_decode(
            q=q[:decode_tokens],
            kv_cache=self_kv_cache,
            swa_metadata=swa_metadata,
            attn_metadata=flashmla_metadata,
            swa_only=swa_only,
            output=output[:decode_tokens],
        )


def install():
    global _installed
    from vllm.models.deepseek_v4.nvidia import flashinfer_sparse as sparse

    actual = sha256(Path(sparse.__file__).read_bytes()).hexdigest()
    if actual != SOURCE_SHA256:
        raise RuntimeError(f"task3 SM120 zero-query source changed: {actual}")
    cls = sparse.DeepseekV4FlashInferSM120Attention
    if _installed:
        if cls._forward_sparse_impl is not forward_sparse_nonempty:
            raise RuntimeError("task3 SM120 zero-query correction was replaced")
        return {"flashinfer_sparse": actual}
    original = cls._forward_sparse_impl
    from inspect import signature
    expected_parameters = tuple(signature(forward_sparse_nonempty).parameters)
    if tuple(signature(original).parameters) != expected_parameters:
        raise RuntimeError("Nightly SM120 sparse dispatcher signature changed")
    if original.__module__ != sparse.__name__:
        raise RuntimeError("SM120 sparse dispatcher already patched by another overlay")
    cls._task3_original_sparse_impl = original
    cls._forward_sparse_impl = forward_sparse_nonempty
    _installed = True
    return {"flashinfer_sparse": actual, "overlay_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
