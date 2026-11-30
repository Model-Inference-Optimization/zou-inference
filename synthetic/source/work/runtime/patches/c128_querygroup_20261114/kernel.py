"""Opt-in C128 prefill: shared-key query groups, independent exact visibility.

This implements the DSV4 C128 semantic contract, not arbitrary sparse lists.
It changes PV arithmetic from stock FP8 to BF16. Numerical and latency gates
are mandatory before use. Importing this module never runs a GPU kernel.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _load_packed(KV, slot, live, D: tl.constexpr, PAGE: tl.constexpr,
                 PAGE_STRIDE: tl.constexpr):
    d = tl.arange(0, D)
    page = slot // PAGE
    offset = slot % PAGE
    base = KV + page[:, None] * PAGE_STRIDE + offset[:, None] * 576
    raw = tl.load(base + d[None, :],
                  live[:, None] & (d[None, :] < 448), other=0)
    fp = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sc = tl.load(KV + page[:, None] * PAGE_STRIDE + PAGE * 576
                 + offset[:, None] * 8 + d[None, :] // 64,
                 live[:, None] & (d[None, :] < 448), other=127)
    nope = fp * tl.exp2(sc.to(tl.float32) - 127.)
    rope_address = base + 448 + tl.maximum(d[None, :] - 448, 0) * 2
    rope = tl.load(rope_address.to(tl.pointer_type(tl.bfloat16)),
                   live[:, None] & (d[None, :] >= 448), other=0)
    return tl.where(d[None, :] < 448, nope, rope.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _querygroup(Q, MAIN, EXTRA, MAIN_BT, EXTRA_BT, TILES, CU, SEQLEN,
                REPLAY, VALID, SINK, OUT, LSE,
                NUM_DECODE: tl.constexpr, Q_T: tl.constexpr, Q_H: tl.constexpr,
                O_T: tl.constexpr, O_H: tl.constexpr,
                MAIN_BT_S: tl.constexpr, EXTRA_BT_S: tl.constexpr,
                MAIN_PAGE: tl.constexpr, EXTRA_PAGE: tl.constexpr,
                MAIN_STRIDE: tl.constexpr, EXTRA_STRIDE: tl.constexpr,
                SM_SCALE: tl.constexpr, WINDOW: tl.constexpr,
                COMPRESS: tl.constexpr, QGROUP: tl.constexpr,
                H_GROUP: tl.constexpr, HEADS: tl.constexpr,
                BN: tl.constexpr, WRITE_LSE: tl.constexpr):
    tile = tl.program_id(0)
    hgroup = tl.program_id(1)
    begin = tl.load(TILES + tile * 3)
    req = tl.load(TILES + tile * 3 + 1)
    count = tl.load(TILES + tile * 3 + 2)
    m = tl.arange(0, QGROUP * H_GROUP)
    qidx = m // H_GROUP
    head = hgroup * H_GROUP + m % H_GROUP
    row = begin + qidx
    row_live = qidx < count
    valid = tl.load(VALID + NUM_DECODE + row, row_live, other=0)
    cu_start = tl.load(CU + req)
    cu_end = tl.load(CU + req + 1)
    prefix = tl.load(SEQLEN + req) - (cu_end - cu_start)
    first_pos = prefix + NUM_DECODE + begin - cu_start
    pos = first_pos + qidx
    replay = tl.load(REPLAY + req)
    row_start = tl.maximum(tl.maximum(pos - WINDOW + 1, 0), replay)
    compressed_len = (pos + 1) // COMPRESS
    d = tl.arange(0, 512)
    q = tl.load(Q + row[:, None] * Q_T + head[:, None] * Q_H + d[None, :],
                row_live[:, None], other=0)
    # The sink is an unscaled logit with value zero, included exactly once.
    maximum = tl.load(SINK + head) * 1.4426950408889634
    denom = tl.full((QGROUP * H_GROUP,), 1., tl.float32)
    accum = tl.full((QGROUP * H_GROUP, 512), 0., tl.float32)
    n = tl.arange(0, BN)
    # Two cache sections, with one shared key tile and independent row masks.
    for section in tl.static_range(2):
        if section == 0:
            start = tl.maximum(tl.maximum(first_pos - WINDOW + 1, 0), replay)
            end = first_pos + count
        else:
            start = 0
            end = (first_pos + count) // COMPRESS
        for tile_n in range(tl.cdiv(tl.maximum(end - start, 0), BN)):
            key_pos = start + tile_n * BN + n
            live_key = key_pos < end
            if section == 0:
                p = tl.load(MAIN_BT + req * MAIN_BT_S + key_pos // MAIN_PAGE,
                            live_key, other=0)
                slots = p * MAIN_PAGE + key_pos % MAIN_PAGE
                kv = _load_packed(MAIN, slots, live_key, 512, MAIN_PAGE, MAIN_STRIDE)
                visible = (key_pos[None, :] >= row_start[:, None]) & (key_pos[None, :] <= pos[:, None])
            else:
                p = tl.load(EXTRA_BT + req * EXTRA_BT_S + key_pos // EXTRA_PAGE,
                            live_key, other=0)
                slots = p * EXTRA_PAGE + key_pos % EXTRA_PAGE
                kv = _load_packed(EXTRA, slots, live_key, 512, EXTRA_PAGE, EXTRA_STRIDE)
                visible = key_pos[None, :] < compressed_len[:, None]
            visible = visible & live_key[None, :] & row_live[:, None] & valid[:, None]
            score = tl.dot(q, tl.trans(kv)) * (SM_SCALE * 1.4426950408889634)
            score = tl.where(visible, score, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(score, 1))
            alpha = tl.exp2(maximum - new_max)
            probability = tl.exp2(score - new_max[:, None])
            accum = accum * alpha[:, None] + tl.dot(probability.to(tl.bfloat16), kv)
            denom = denom * alpha + tl.sum(probability, 1)
            maximum = new_max
    result = tl.where(valid[:, None], accum / denom[:, None], 0.)
    tl.store(OUT + row[:, None] * O_T + head[:, None] * O_H + d[None, :], result,
             row_live[:, None])
    if WRITE_LSE:
        tl.store(LSE + row * HEADS + head,
                 tl.where(valid, maximum + tl.log2(denom), -float("inf")), row_live)


def make_tiles(query_starts, num_decodes, qgroup=4):
    """CPU only; tile rows are relative to the contiguous prefill view."""
    starts = [int(v) for v in query_starts]
    if qgroup not in (1, 2, 4, 8):
        raise ValueError("qgroup must be 1, 2, 4, or 8")
    base = starts[num_decodes]
    tiles = []
    for req in range(num_decodes, len(starts) - 1):
        for begin in range(starts[req], starts[req + 1], qgroup):
            tiles.append((begin - base, req, min(qgroup, starts[req + 1] - begin)))
    return tiles


def run(q, main, extra, main_table, extra_table, tiles, cu, seq_lens,
        replay, valid, sink, output, *, num_decode_tokens=0, scale=None,
        window=128, qgroup=4, head_group=16, block_n=16, lse=None):
    if q.dtype != torch.bfloat16 or q.ndim != 3 or q.shape[1:] != (64, 512):
        raise ValueError("Requires BF16 Q[T,64,512]")
    if output.shape != q.shape or output.dtype != q.dtype:
        raise ValueError("Output must match Q")
    if qgroup * head_group not in (32, 64) or 64 % head_group:
        raise ValueError("Supported matrix rows are 32 or 64 with whole head groups")
    if main.dtype != torch.uint8 or extra.dtype != torch.uint8:
        raise ValueError("Requires raw uint8 DSV4 FP8 footer caches")
    if main.shape[1] != 256 or extra.shape[1] != 2:
        raise ValueError("Requires SWA page 256 and C128 page 2")
    if main.stride(0) < 256 * 584 or extra.stride(0) < 2 * 584:
        raise ValueError("Packed cache page stride too small")
    if tiles.ndim != 2 or tiles.shape[1] != 3 or not tiles.is_contiguous():
        raise ValueError("Tiles must be contiguous [groups,3]")
    if sink.shape != (64,) or sink.dtype != torch.float32:
        raise ValueError("Requires FP32 sink[64]")
    if block_n not in (16, 32, 64):
        raise ValueError("block_n must be 16,32,64")
    if tiles.shape[0] == 0:
        return
    _querygroup[(tiles.shape[0], 64 // head_group)](
        q, main, extra, main_table, extra_table, tiles, cu, seq_lens, replay,
        valid, sink, output, output if lse is None else lse,
        int(num_decode_tokens), q.stride(0), q.stride(1), output.stride(0), output.stride(1),
        main_table.stride(0), extra_table.stride(0), 256, 2, main.stride(0), extra.stride(0),
        float(512 ** -0.5 if scale is None else scale), int(window), 128,
        qgroup, head_group, 64, block_n, lse is not None,
        num_warps=8 if qgroup * head_group == 64 else 4, num_stages=1)
