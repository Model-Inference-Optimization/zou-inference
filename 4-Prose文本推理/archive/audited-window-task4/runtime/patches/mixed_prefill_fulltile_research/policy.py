"""Host-only eligibility for exact DSv4 C4A full-tile prefill specialization.
No GPU tensors or GPU-to-host synchronization are used here.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class PrefillContract:
    compress_ratio: int
    window_size: int
    topk: int
    query_lens: tuple[int, ...]
    seq_lens: tuple[int, ...]
    query_rows: int
    causal: bool = True
    padded: bool = False
    bounded_replay: bool = False
    image_visibility: bool = False
    exact_prefill_lengths: bool = True
    packed_fp8_dsv4: bool = True

def fulltile_eligible(c: PrefillContract) -> bool:
    if not (c.compress_ratio == 4 and c.packed_fp8_dsv4 and c.causal):
        return False
    if c.padded or c.bounded_replay or c.image_visibility or not c.exact_prefill_lengths:
        return False
    if c.window_size <= 0 or c.window_size % 64 or c.topk <= 0 or c.topk % 64:
        return False
    if len(c.query_lens) == 0 or len(c.query_lens) != len(c.seq_lens):
        return False
    if any(q <= 0 or s < q for q, s in zip(c.query_lens, c.seq_lens)):
        return False
    if sum(c.query_lens) != c.query_rows:
        return False
    # seq_lens_cpu_upper_bound is documented exact for real prefill rows,
    # unlike async-spec decode rows. Keep the proof restricted to those rows.
    min_prefix = min(s-q for q, s in zip(c.query_lens, c.seq_lens))
    return min_prefix >= max(c.window_size, c.topk * c.compress_ratio)
