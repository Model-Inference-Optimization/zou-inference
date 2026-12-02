"""CPU-only eligibility for near-uniform, eager DP4 BF16 reduce-scatter."""
from dataclasses import dataclass
from operator import index


@dataclass(frozen=True)
class Plan:
    enabled: bool
    reason: str
    counts: tuple[int, ...]
    offsets: tuple[int, ...]
    total: int
    wire_rows: int
    ratio: float


def _integer(value, name):
    if isinstance(value, bool):
        raise ValueError(name + " must be an integer, not bool")
    try:
        return index(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(name + " must be an integer") from exc


def plan(counts, *, hidden=4096, dtype='bfloat16', contiguous=True, dim=0,
         capturing=False, max_local_rows=17152, world_size=4):
    """Select only valid DP4 inputs; this function allocates no device objects.

    The caller must additionally establish SUM and a real BF16/contiguous CUDA
    input/output contract before calling a collective. The protocol remains
    eager-only. Counts must be the same agreed source-rank vector on all ranks.
    """
    capacity = _integer(max_local_rows, "max_local_rows")
    if not 1 <= capacity <= 17152:
        raise ValueError("max_local_rows must be in 1..17152")
    try:
        values = tuple(counts)
    except TypeError as exc:
        raise ValueError("counts must contain exactly four integer rows") from exc
    if len(values) != 4:
        raise ValueError("counts must contain exactly four integer rows")
    values = tuple(_integer(n, "count") for n in values)
    if any(n < 0 or n > capacity for n in values):
        raise ValueError("counts must be nonnegative and within max_local_rows")
    offsets = [0]
    for n in values:
        offsets.append(offsets[-1] + n)
    total = offsets[-1]
    width = max(values)
    ratio = 0.0 if total == 0 else 4 * width / total

    def result(enabled, reason):
        return Plan(enabled, reason, values, tuple(offsets), total, width, ratio)

    if world_size != 4:
        return result(False, "unsupported_world")
    if hidden != 4096:
        return result(False, "unsupported_hidden")
    if dtype != 'bfloat16':
        return result(False, "unsupported_dtype")
    if contiguous is not True:
        return result(False, "noncontiguous")
    if dim != 0:
        return result(False, "unsupported_dim")
    if capturing is not False:
        return result(False, "capturing")
    if total == 0:
        return result(False, "zero_total")
    if min(values) == 0:
        return result(False, "empty_rank")
    if min(values) == width:
        return result(False, "uniform_native")
    # 4W/S <= 23/20. Avoid roundoff at the exact 1.15 eligibility boundary.
    if 80 * width > 23 * total:
        return result(False, "padding_ratio")
    return result(True, "near_uniform")
