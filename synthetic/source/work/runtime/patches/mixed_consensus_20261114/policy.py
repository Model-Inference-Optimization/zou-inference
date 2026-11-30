"""Pure CPU decision for the fixed task3 DP4 / TP1 / K3 / 32-seq contract."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Decision:
    split: bool
    reason: str
    real_rows: int
    padded_rows: int

def decide(counts, *, enabled, num_ubatches, threshold):
    counts = tuple(int(x) for x in counts)
    if len(counts) != 4 or any(x < 0 for x in counts):
        raise ValueError("Expected four nonnegative DP token counts")
    real, padded = sum(counts), 4 * max(counts)
    def answer(split, reason):
        return Decision(split, reason, real, padded)
    if not enabled or num_ubatches != 2:
        return answer(False, "disabled_or_wrong_ubatches")
    # At most 32 requests * (1+K3) rows, even for variable-length decode.
    # A larger rank therefore proves global prefill in this pinned scope.
    if max(counts) <= 128:
        return answer(False, "whole_decode_or_small_prefill")
    if max(counts) < threshold:
        return answer(False, "below_prefill_threshold")
    # Do not introduce empty-rank execution; existing empty-second-ubatch
    # handling still applies to positive but imbalanced ranks.
    if min(counts) < num_ubatches:
        return answer(False, "empty_or_unsplittable_rank")
    # Mixed trace compute=8104.75ms, communication=3748.18ms:
    # the ideal overlap bound permits <=1.462x rows at linear compute cost.
    # 7/5=1.4 stays inside that bound; it is a hypothesis guard, not a speed claim.
    if 5 * padded > 7 * real:
        return answer(False, "padding_exceeds_40_percent")
    return answer(True, "global_mixed_density_guard_passed")
