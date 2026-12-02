"""Standalone deterministic cutoff repair, native selector still called once."""
import torch
from vllm.triton_utils import triton, tl


@triton.jit
def _repair(logits, starts, ends, out, status,
            WIDTH: tl.constexpr, STRIDE0: tl.constexpr, STRIDE1: tl.constexpr,
            BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    slot = tl.arange(0, 512)
    lo = tl.load(starts + row)
    hi = tl.load(ends + row)
    geometry = (lo >= 0) & (hi >= lo) & (hi <= WIDTH)
    valid = (col >= lo) & (col < hi) & (col < WIDTH) & geometry
    score = tl.load(logits + row * STRIDE0 + col * STRIDE1, col < WIDTH, other=-float('inf'))
    nan = tl.sum((valid & (score != score)).to(tl.int32), 0) > 0
    # rowStarts/Ends define validity. -inf INSIDE that extent is still a
    # sortable score; only absent positions produce -1 padding.
    available = valid
    count = tl.sum(available.to(tl.int32), 0)
    expected = tl.minimum(count, 512)
    ids = tl.load(out + row * 512 + slot)
    # Native prefill IDs are request-local, relative to rowStarts.
    idok = (ids >= 0) & (ids < hi - lo) & geometry
    ns = tl.load(logits + row * STRIDE0 + (lo + ids) * STRIDE1, idok, other=-float('inf'))
    nvalid = idok
    ncount = tl.sum(nvalid.to(tl.int32), 0)
    cutoff = tl.min(tl.where(nvalid, ns, float('inf')), 0)
    # Short extents retain every original position, including score -inf.
    cutoff = tl.where(count < 512, -float('inf'), cutoff)
    greater = available & (score > cutoff)
    tied = available & (score == cutoff)
    above = tl.sum(greater.to(tl.int32), 0)
    tiecount = tl.sum(tied.to(tl.int32), 0)
    need = expected - above
    sorted_native = tl.sort(tl.where(nvalid, ids, 2147483647), descending=False)
    previous = tl.gather(sorted_native, tl.maximum(slot - 1, 0), 0)
    duplicate = tl.sum(((slot > 0) & (sorted_native < 2147483647) & (sorted_native == previous)).to(tl.int32), 0) > 0
    bad = (~geometry) | nan | (ncount != expected) | duplicate | (above > expected) | (need < 0) | (tiecount < need)
    code = tl.where(~geometry, 1, tl.where(nan, 2, tl.where(bad, 3, 0)))
    ambiguous = (tiecount > need) & (need > 0)
    tl.store(status + row * 4 + 0, code)
    tl.store(status + row * 4 + 1, ambiguous.to(tl.int32))
    tl.store(status + row * 4 + 2, above)
    tl.store(status + row * 4 + 3, need)
    if not bad:
        if ambiguous or count < 512:
            tieprefix = tl.cumsum(tied.to(tl.int32), 0)
            chosen = greater | (tied & (tieprefix <= need))
            dest = tl.cumsum(chosen.to(tl.int32), 0) - 1
            tl.store(out + row * 512 + slot, -1)
            tl.debug_barrier()
            tl.store(out + row * 512 + dest, col - lo, chosen & (dest >= 0) & (dest < 512))
        else:
            # Unambiguous native membership: same original IDs, sort only.
            ordered = sorted_native
            tl.store(out + row * 512 + slot, tl.where(ordered == 2147483647, -1, ordered))


def repair(logits, starts, ends, output, status):
    if logits.dtype != torch.float32 or logits.ndim != 2 or not 1 <= logits.shape[1] <= 65536:
        raise RuntimeError('Bounded original FP32 logits width1..65536 required')
    n = logits.shape[0]
    if output.dtype != torch.int32 or output.shape != (n, 512) or not output.is_contiguous():
        raise RuntimeError('Native contiguous destination rows×512 required')
    if starts.dtype != torch.int32 or ends.dtype != torch.int32 or starts.shape != (n,) or ends.shape != (n,):
        raise RuntimeError('Actual row starts/ends int32 required')
    if status.dtype != torch.int32 or status.shape != (n, 4) or not status.is_contiguous():
        raise RuntimeError('Explicit fixed rows×4 status workspace required')
    if any(t.device != logits.device for t in (starts, ends, output, status)):
        raise RuntimeError('Same device required')
    if n:
        _repair[(n,)](logits, starts, ends, output, status, logits.shape[1], logits.stride(0), logits.stride(1),
                      triton.next_power_of_2(logits.shape[1]), num_warps=8)
    return output


def native_then_repair(ops, logits, starts, ends, output, status):
    # Caller owns fixed buffers and CUDA stream; no allocation or host sync.
    ops.top_k_per_row_prefill(logits, starts, ends, output, logits.shape[0], logits.stride(0), logits.stride(1), 512)
    return repair(logits, starts, ends, output, status)
