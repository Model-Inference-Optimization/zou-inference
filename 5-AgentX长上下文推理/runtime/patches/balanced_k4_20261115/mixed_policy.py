"""Pure CPU decision for the fixed task3 DP4 / TP1 / K4 / 32-seq contract."""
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
    # K4 produces at most 32 requests * (1+4) query rows per DP rank.
    if max(counts) <= 160:
        return answer(False, "whole_decode_or_small_prefill")
    if max(counts) < threshold:
        return answer(False, "below_prefill_threshold")
    if min(counts) < num_ubatches:
        return answer(False, "empty_or_unsplittable_rank")
    # Keep the padded work within the measured overlap hypothesis bound.
    if 5 * padded > 7 * real:
        return answer(False, "padding_exceeds_40_percent")
    return answer(True, "global_mixed_density_guard_passed")
