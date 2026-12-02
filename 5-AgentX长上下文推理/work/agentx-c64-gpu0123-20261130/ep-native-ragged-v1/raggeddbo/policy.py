"""Actual per-rank token partitioning for expert-parallel microbatch execution."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Plan:
    enabled: bool
    counts: tuple[int, ...]
    lanes: tuple[tuple[int, ...], ...]
    reason: str

def plan(counts, num_lanes, allowed=True):
    counts=tuple(int(n) for n in counts)
    if len(counts)!=4 or any(n<0 or n>8576 for n in counts):
        raise ValueError('Expected four task3 counts in 0..8576')
    if not allowed or num_lanes<2 or min(counts)<num_lanes:
        return Plan(False,counts,(),'native_unsplit')
    # Native K5 verification has at most 32*6 rows. Preserve its graph path.
    if max(counts)<=192:
        return Plan(False,counts,(),'decode_graph')
    lanes=tuple(tuple((n//num_lanes if i<num_lanes-1 else n-(num_lanes-1)*(n//num_lanes))
                      for n in counts) for i in range(num_lanes))
    assert all(sum(lane[r] for lane in lanes)==counts[r] for r in range(4))
    assert all(n>0 for lane in lanes for n in lane)
    return Plan(True,counts,lanes,'ragged_eager')
