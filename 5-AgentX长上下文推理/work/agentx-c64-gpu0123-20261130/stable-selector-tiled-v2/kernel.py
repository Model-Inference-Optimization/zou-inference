"""Exact native membership repair with device cutoff and bounded tile scans.

No new selector, score changes or host-derived active-width specialization.
Caller owns four buffers and its stream; every call overwrites all active data.
"""
import torch
from vllm.triton_utils import triton, tl

TILE = 1024


@triton.jit
def _meta(L, S, E, O, C, M, TMP, WIDTH: tl.constexpr,
          LS0: tl.constexpr, LS1: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, 512)
    lo, hi = tl.load(S + r), tl.load(E + r)
    geometry = (lo >= 0) & (hi >= lo) & (hi <= WIDTH)
    length = tl.where(geometry, hi - lo, 0)
    expected = tl.minimum(length, 512)
    ids = tl.load(O + r * 512 + j)
    valid = (ids >= 0) & (ids < length) & geometry
    count = tl.sum(valid.to(tl.int32), 0)
    score = tl.load(L + r * LS0 + (lo + ids) * LS1,
                    valid, other=-float('inf'))
    cutoff = tl.min(tl.where(valid, score, float('inf')), 0)
    cutoff = tl.where(length < 512, -float('inf'), cutoff)
    ordered = tl.sort(tl.where(valid, ids, 2147483647), descending=False)
    prev = tl.gather(ordered, tl.maximum(j - 1, 0), 0)
    duplicate = tl.sum(((j > 0) & (ordered < 2147483647) & (ordered == prev)).to(tl.int32), 0) > 0
    strict = valid & (score > cutoff)
    above = tl.sum(strict.to(tl.int32), 0)
    need = expected - above
    bad = (count != expected) | duplicate
    code = tl.where(~geometry, 1, tl.where(bad, 3, 0))
    tl.store(C + r, cutoff)
    tl.store(M + r * 4 + 0, code)
    tl.store(M + r * 4 + 1, expected)
    tl.store(M + r * 4 + 2, above)
    tl.store(M + r * 4 + 3, need)
    tl.store(TMP + r * 512 + j, 2147483647)
    tl.debug_barrier()
    dest = tl.cumsum(strict.to(tl.int32), 0) - 1
    tl.store(TMP + r * 512 + dest, ids, strict & (dest >= 0) & (dest < 512))


@triton.jit
def _counts(L, S, E, C, COUNTS, WIDTH: tl.constexpr,
            LS0: tl.constexpr, LS1: tl.constexpr, NT: tl.constexpr,
            TILE: tl.constexpr):
    r, tile = tl.program_id(0), tl.program_id(1)
    x = tile * TILE + tl.arange(0, TILE)
    lo, hi = tl.load(S + r), tl.load(E + r)
    geometry = (lo >= 0) & (hi >= lo) & (hi <= WIDTH)
    valid = geometry & (x >= lo) & (x < hi) & (x < WIDTH)
    score = tl.load(L + r * LS0 + x * LS1, valid, other=-float('inf'))
    cutoff = tl.load(C + r)
    base = (r * NT + tile) * 3
    tl.store(COUNTS + base + 0, tl.sum((valid & (score > cutoff)).to(tl.int32), 0))
    tl.store(COUNTS + base + 1, tl.sum((valid & (score == cutoff)).to(tl.int32), 0))
    tl.store(COUNTS + base + 2, tl.sum((valid & (score != score)).to(tl.int32), 0))


@triton.jit
def _ties(L, S, E, C, M, COUNTS, TMP, STATUS, WIDTH: tl.constexpr,
          LS0: tl.constexpr, LS1: tl.constexpr, NT: tl.constexpr,
          TB: tl.constexpr, TILE: tl.constexpr):
    r, tile = tl.program_id(0), tl.program_id(1)
    t = tl.arange(0, TB)
    ac = tl.load(COUNTS + (r * NT + t) * 3 + 0, t < NT, other=0)
    tc = tl.load(COUNTS + (r * NT + t) * 3 + 1, t < NT, other=0)
    nc = tl.load(COUNTS + (r * NT + t) * 3 + 2, t < NT, other=0)
    above = tl.load(M + r * 4 + 2)
    need = tl.load(M + r * 4 + 3)
    expected = tl.load(M + r * 4 + 1)
    meta_code = tl.load(M + r * 4)
    actual_above, ties = tl.sum(ac, 0), tl.sum(tc, 0)
    nan = tl.sum(nc, 0) > 0
    bad = (actual_above != above) | (above > expected) | (need < 0) | (ties < need)
    code = tl.where(meta_code == 1, 1, tl.where(nan, 2, tl.where((meta_code != 0) | bad, 3, 0)))
    ambiguous = (ties > need) & (need > 0)
    if tile == 0:
        tl.store(STATUS + r * 4 + 0, code)
        tl.store(STATUS + r * 4 + 1, ambiguous.to(tl.int32))
        tl.store(STATUS + r * 4 + 2, actual_above)
        tl.store(STATUS + r * 4 + 3, need)
    if (code == 0) & ambiguous:
        prefix = tl.sum(tl.where(t < tile, tc, 0), 0)
        x = tile * TILE + tl.arange(0, TILE)
        lo, hi = tl.load(S + r), tl.load(E + r)
        valid = (x >= lo) & (x < hi) & (x < WIDTH)
        score = tl.load(L + r * LS0 + x * LS1, valid, other=-float('inf'))
        cutoff = tl.load(C + r)
        tied = valid & (score == cutoff)
        order = prefix + tl.cumsum(tied.to(tl.int32), 0)
        chosen = tied & (order <= need)
        dest = above + order - 1
        tl.store(TMP + r * 512 + dest, x - lo, chosen & (dest >= 0) & (dest < 512))


@triton.jit
def _finish(O, TMP, STATUS, S, E):
    r = tl.program_id(0)
    j = tl.arange(0, 512)
    code, ambiguous = tl.load(STATUS + r * 4), tl.load(STATUS + r * 4 + 1)
    if code == 0:
        if ambiguous != 0:
            ids = tl.load(TMP + r * 512 + j)
        else:
            native = tl.load(O + r * 512 + j)
            length = tl.load(E + r) - tl.load(S + r)
            ids = tl.where((native >= 0) & (native < length), native, 2147483647)
        ids = tl.sort(ids, descending=False)
        tl.store(O + r * 512 + j, tl.where(ids == 2147483647, -1, ids))


def allocate(rows, width, device):
    tiles = triton.cdiv(width, TILE)
    return (torch.empty(rows, dtype=torch.float32, device=device),
            torch.empty((rows, 4), dtype=torch.int32, device=device),
            torch.empty((rows, tiles, 3), dtype=torch.int32, device=device),
            torch.empty((rows, 512), dtype=torch.int32, device=device))


def repair(logits, starts, ends, output, status, buffers):
    n, width = logits.shape
    if logits.dtype != torch.float32 or not 1 <= width <= 81920 or logits.stride(1) != 1:
        raise ValueError('Bounded original FP32 logits, contiguous columns')
    tiles = triton.cdiv(width, TILE)
    cutoff, meta, counts, temp = buffers
    expected = [(cutoff, (n,), torch.float32), (meta, (n, 4), torch.int32),
                (counts, (n, tiles, 3), torch.int32), (temp, (n, 512), torch.int32),
                (output, (n, 512), torch.int32), (status, (n, 4), torch.int32),
                (starts, (n,), torch.int32), (ends, (n,), torch.int32)]
    for value, shape, dtype in expected:
        if value.shape != shape or value.dtype != dtype or not value.is_contiguous() or value.device != logits.device:
            raise ValueError('Caller-owned exact shape/dtype/stream workspace')
    if n:
        _meta[(n,)](logits, starts, ends, output, cutoff, meta, temp, width, logits.stride(0), 1, num_warps=4)
        _counts[(n, tiles)](logits, starts, ends, cutoff, counts, width, logits.stride(0), 1, tiles, TILE, num_warps=4)
        _ties[(n, tiles)](logits, starts, ends, cutoff, meta, counts, temp, status,
                           width, logits.stride(0), 1, tiles, triton.next_power_of_2(tiles), TILE, num_warps=4)
        _finish[(n,)](output, temp, status, starts, ends, num_warps=4)
    return output
