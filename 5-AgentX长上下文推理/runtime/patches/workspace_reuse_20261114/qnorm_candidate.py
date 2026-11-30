"""Isolated, opt-in DSV4 eager Q workspace candidate; not GPU validated yet.

The native KV-only path is kept unchanged (q_head_padded=0). A separate Triton
Q RMSNorm/GPT-J RoPE kernel writes a caller-owned output. Captured/compiled paths
use the original allocating op. Leases live through _prepare_and_attn, including
all sparse-attention consumers, and are separated by stream and DBO lane.

Upstream be47189f3 csrc/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu:
  767-769: q_head_padded=0 dispatches LAUNCH(0,false,false), not zero grid.
  667-670: grid=ceil(N*(padded_heads+1)/8); for KV-only it is ceil(N/8).
  1198-1206: regular Q output is new_empty([N,padded_heads,512]).
The KV-only launch has no Q slots; negative/DP-padded KV slots retain native
handling. It still returns an empty zero-element Tensor, not a large Q buffer.
"""
from __future__ import annotations

import contextvars
from contextlib import ExitStack
from functools import wraps
import threading

import torch
import triton
import triton.language as tl

from .pool import ScratchPool


@triton.jit
def _qnorm_rope_out_kernel(Q, POS, COS, OUT, N: tl.constexpr,
                           LIVE_HEADS: tl.constexpr, PAD_HEADS: tl.constexpr,
                           EPS: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, 512)
    if head < LIVE_HEADS:
        x = tl.load(Q + (row * LIVE_HEADS + head) * 512 + d).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 512.0) + EPS)
        x = x * inv
        paired = tl.gather(x, d ^ 1, axis=0)
        position = tl.load(POS + row)
        rope_d = (d - 448) // 2
        c = tl.load(COS + position * 64 + rope_d, mask=d >= 448, other=0.0)
        s = tl.load(COS + position * 64 + 32 + rope_d,
                    mask=d >= 448, other=0.0)
        rotated = tl.where((d & 1) == 0, x * c - paired * s,
                            paired * s + x * c)
        result = tl.where(d >= 448, rotated, x)
        tl.store(OUT + (row * PAD_HEADS + head) * 512 + d, result)
    else:
        tl.store(OUT + (row * PAD_HEADS + head) * 512 + d, 0.0)


def qnorm_rope_out(q, positions, cos_sin_cache, out, eps):
    """Only Q math; caller owns lifetime of contiguous out [N,Hpad,512]."""
    if q.dtype != torch.bfloat16 or out.dtype != q.dtype:
        raise ValueError("This candidate is restricted to DSV4 BF16 Q")
    if q.ndim != 3 or q.shape[2] != 512 or out.ndim != 3:
        raise ValueError("Expected Q [N,H,512] and output [N,Hpad,512]")
    if out.shape[0] != q.shape[0] or out.shape[2] != 512 or out.shape[1] < q.shape[1]:
        raise ValueError("Invalid Q output shape")
    if not q.is_contiguous() or not out.is_contiguous():
        raise ValueError("Q and output must be contiguous")
    if q.device != out.device or q.device != positions.device or q.device != cos_sin_cache.device:
        raise ValueError("Q, positions, phase cache and output must share device")
    if positions.dtype != torch.int64 or cos_sin_cache.dtype != torch.float32:
        raise ValueError("Expected int64 positions and fp32 phase cache")
    if tuple(positions.shape) != (q.shape[0],) or cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != 64:
        raise ValueError("Invalid positions/phase shape")
    if q.untyped_storage().data_ptr() == out.untyped_storage().data_ptr():
        raise ValueError("Caller output must not alias input Q")
    if q.shape[0]:
        _qnorm_rope_out_kernel[(q.shape[0], out.shape[1])](
            q, positions, cos_sin_cache, out, q.shape[0], q.shape[1], out.shape[1],
            float(eps), num_warps=4)
    return out


def split_qnorm_kv_out(q, kv, k_cache, slot_mapping, positions, cos_sin_cache,
                      out, eps, cache_block_size, native_op=None):
    """Keep native KV quantization/insertion and place Q result in caller out.

    This direct API is for explicit probes. The model overlay below bypasses
    all capture/compile calls before choosing it. It does not mutate input Q/KV.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Split Q scratch candidate is eager-only")
    if native_op is None:
        native_op = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
    native_op(q, kv, k_cache, slot_mapping, positions, cos_sin_cache,
              0, float(eps), int(cache_block_size), False, False, True, False)
    return qnorm_rope_out(q, positions, cos_sin_cache, out, eps)


def reference_qnorm_rope(q, positions, cos_sin_cache, padded_heads, eps):
    """CPU/GPU mathematical reference, not a replacement native KV encoder."""
    x = q.float()
    x = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + float(eps))
    phase = cos_sin_cache[positions]
    c, s = phase[:, :32].unsqueeze(1), phase[:, 32:].unsqueeze(1)
    even, odd = x[..., 448::2], x[..., 449::2]
    rotated = torch.stack((even * c - odd * s, even * s + odd * c), dim=-1)
    result = torch.empty((q.shape[0], padded_heads, 512), dtype=q.dtype, device=q.device)
    result[:, :q.shape[1], :448] = x[..., :448]
    result[:, :q.shape[1], 448:] = rotated.flatten(-2).to(q.dtype)
    result[:, q.shape[1]:] = 0
    return result


_CURRENT_SCOPE = contextvars.ContextVar("task3_qnorm_consumer_scope", default=None)
_OVERLAY = None


def _bypass_capture_or_compile():
    if torch.compiler.is_compiling():
        return True
    return torch.cuda.is_current_stream_capturing()


class QNormReuseOverlay:
    def __init__(self, *, max_rows=8192, max_cached_bytes=1024**3):
        self.max_rows = int(max_rows)
        self.pool = ScratchPool(max_cached_bytes=int(max_cached_bytes), max_slots_per_key=2)
        self.counters = dict(candidate_calls=0, original_calls=0,
                             capture_compile_bypass=0, unsupported_bypass=0,
                             pool_fallback=0)
        self.target_class = None

    @staticmethod
    def _lane():
        from vllm.v1.worker.ubatching import dbo_current_ubatch_id
        return int(dbo_current_ubatch_id())

    def install(self):
        from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import DeepseekV4FlashInferSM120Attention
        cls = DeepseekV4FlashInferSM120Attention
        if hasattr(cls, "_task3_qnorm_reuse_overlay"):
            raise RuntimeError("Qnorm reuse overlay already installed")
        original_prepare = cls._prepare_and_attn
        original_fused = cls._fused_qnorm_rope_kv_insert
        overlay = self

        @wraps(original_prepare)
        def prepare(module, *args, **kwargs):
            if _bypass_capture_or_compile():
                overlay.counters["capture_compile_bypass"] += 1
                return original_prepare(module, *args, **kwargs)
            # A returned Q remains leased until forward_mqa has queued every
            # consumer. ExitStack releases on normal completion and exceptions.
            with ExitStack() as stack:
                token = _CURRENT_SCOPE.set(stack)
                try:
                    return original_prepare(module, *args, **kwargs)
                finally:
                    _CURRENT_SCOPE.reset(token)

        @wraps(original_fused)
        def fused(module, q, kv, positions, attn_metadata):
            stack = _CURRENT_SCOPE.get()
            if stack is None or _bypass_capture_or_compile():
                overlay.counters["original_calls"] += 1
                return original_fused(module, q, kv, positions, attn_metadata)
            cache = module.swa_cache_layer.kv_cache
            metadata = attn_metadata.get(module.swa_cache_layer.prefix) if isinstance(attn_metadata, dict) else None
            if (metadata is None or cache.dtype != torch.uint8 or q.dtype != torch.bfloat16
                    or q.device.type != "cuda" or q.shape[0] > overlay.max_rows
                    or q.shape[2] != 512 or module.padded_heads != 64
                    or not q.is_contiguous() or not kv.is_contiguous()):
                overlay.counters["unsupported_bypass"] += 1
                return original_fused(module, q, kv, positions, attn_metadata)
            stream = torch.cuda.current_stream(q.device)
            lane = overlay._lane()
            key = ("dsv4-qnorm", lane, int(stream.cuda_stream))
            lease = overlay.pool.acquire(
                key, (q.shape[0], module.padded_heads, 512), q.dtype, q.device,
                capacity_shape=(overlay.max_rows, module.padded_heads, 512),
                producer_stream=stream)
            if lease is None:
                overlay.counters["pool_fallback"] += 1
                return original_fused(module, q, kv, positions, attn_metadata)
            # Release after the complete outer consumer scope, not here.
            stack.callback(lambda: lease.release(torch.cuda.current_stream(q.device)))
            overlay.counters["candidate_calls"] += 1
            return split_qnorm_kv_out(
                q, kv, cache.view(cache.shape[0], -1), metadata.slot_mapping,
                positions, module.rotary_emb.cos_sin_cache, lease.tensor,
                module.eps, metadata.block_size)

        cls._prepare_and_attn = prepare
        cls._fused_qnorm_rope_kv_insert = fused
        cls._task3_qnorm_reuse_overlay = self
        self.target_class = cls
        return self

    def status(self):
        return dict(self.counters, max_rows=self.max_rows, pool=self.pool.status(),
                    installed=self.target_class is not None, gpu_numerically_validated=False)


def install(*, max_rows=8192, max_cached_bytes=1024**3):
    """Explicit worker-start hook; module import alone installs nothing."""
    global _OVERLAY
    if _OVERLAY is not None:
        raise RuntimeError("Qnorm reuse candidate already installed")
    _OVERLAY = QNormReuseOverlay(max_rows=max_rows, max_cached_bytes=max_cached_bytes).install()
    return _OVERLAY


def status():
    return _OVERLAY.status() if _OVERLAY is not None else {"installed": False}


_DRAFT_CONTEXT_STATE = {"installed": False, "candidate_calls": 0, "original_calls": 0}


def native_context_kv_only(kv, k_cache_2d, slot_mapping, positions,
                           cos_sin_cache, eps, cache_block_size, native_op=None):
    """No Q consumer: alias read-only KV as dummy Q, request native KV-only.

    qpad=0 dispatches a compile-time KV-only kernel. The q pointer is never read
    or written; q_in still needs valid dimensions/dtype for native validation.
    The original native kernel retains all negative-slot and DP-padding rules.
    """
    if kv.ndim != 2 or kv.shape[1] != 512 or not kv.is_contiguous():
        raise ValueError("Expected contiguous KV [N,512]")
    if kv.shape[0] == 0:
        return
    if native_op is None:
        native_op = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
    native_op(kv.view(kv.shape[0], 1, 512), kv, k_cache_2d, slot_mapping,
              positions, cos_sin_cache, 0, float(eps), int(cache_block_size),
              False, False, True, False)


def install_draft_context_kv_only():
    """Explicit independent worker hook; leaves other cache formats unchanged."""
    from vllm.models.deepseek_v4.nvidia import dspark
    if _DRAFT_CONTEXT_STATE["installed"]:
        raise RuntimeError("Draft context KV-only candidate already installed")
    original = dspark._insert_context_kv

    @wraps(original)
    def context_insert(attn, kv, positions, slot_mapping):
        cache = attn.swa_cache_layer.kv_cache
        if (_bypass_capture_or_compile() or cache.dtype != torch.uint8
                or kv.dtype != torch.bfloat16 or not kv.is_contiguous()):
            _DRAFT_CONTEXT_STATE["original_calls"] += 1
            return original(attn, kv, positions, slot_mapping)
        _DRAFT_CONTEXT_STATE["candidate_calls"] += 1
        return native_context_kv_only(
            kv, cache.view(cache.shape[0], -1), slot_mapping, positions,
            attn.rotary_emb.cos_sin_cache, attn.eps,
            attn.swa_cache_layer.block_size)

    dspark._insert_context_kv = context_insert
    _DRAFT_CONTEXT_STATE["installed"] = True
    return _DRAFT_CONTEXT_STATE


def draft_context_status():
    return dict(_DRAFT_CONTEXT_STATE)
