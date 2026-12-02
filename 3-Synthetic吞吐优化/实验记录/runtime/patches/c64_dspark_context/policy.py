"""CPU-only planning for exact K4 DSpark FULL graph overflow context."""
from dataclasses import dataclass
from numbers import Integral

WINDOW = 128
MAX_REJECTED = 4
KEEP = WINDOW + MAX_REJECTED


@dataclass(frozen=True)
class Plan:
    num_tokens: int
    graph_prefix: int
    boundaries: tuple[int, ...]
    indices: tuple[int, ...]

    @property
    def saved_rows(self):
        return self.num_tokens - self.graph_prefix - len(self.indices)


def plan_overflow(boundaries, *, num_reqs, num_tokens, graph_prefix):
    """No tensor scalar reads; InputBatch.query_start_loc_np is authoritative.

    The original graph still processes [0, graph_prefix). Keep each request's
    last WINDOW+MAX_REJECTED rows in the eager overflow. A caller must establish
    fixed K4, nonadaptive verification, SW128-only draft attention and a
    contiguous request token span before using this plan.
    """
    if not all(isinstance(x, Integral) and not isinstance(x, bool)
               for x in (num_reqs, num_tokens, graph_prefix)):
        raise ValueError("integer dimensions required")
    if not (0 < num_reqs <= 32 and 0 <= graph_prefix < num_tokens <= 8576):
        raise ValueError("unqualified dimensions")
    values = tuple(boundaries)
    if len(values) != num_reqs + 1:
        raise ValueError("boundary size mismatch")
    if not all(isinstance(x, Integral) and not isinstance(x, bool) for x in values):
        raise ValueError("integer CPU boundaries required")
    values = tuple(map(int, values))
    if values[0] != 0 or values[-1] != num_tokens:
        raise ValueError("boundary endpoints mismatch")
    if any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError("empty, unordered, or overlapping request span")
    indices = tuple(i for a, b in zip(values, values[1:])
                    for i in range(max(a, graph_prefix, b - KEEP), b))
    result = Plan(int(num_tokens), int(graph_prefix), values, indices)
    if result.saved_rows <= 0:
        raise ValueError("no redundant context rows")
    return result


def visible_context_indices(boundaries, rejected, *, query_width=4, window=128):
    """Independent CPU oracle for block-anchored noncausal SWA visibility.

    Return the new context keys that any query token can read. Existing keys
    from earlier target steps are intentionally outside this list; they remain
    in cache and this overlay never alters them.
    """
    if len(boundaries) != len(rejected) + 1:
        raise ValueError("oracle dimensions")
    output = set()
    for a, b, r in zip(boundaries, boundaries[1:], rejected):
        if not (0 <= r <= MAX_REJECTED and r < b - a):
            raise ValueError("rejection outside fixed-K4 bound")
        valid_end = b - r
        # Noncausal DSpark attends all query positions together, anchored at the
        # end of valid context, with the last window context keys.
        output.update(range(max(a, valid_end - window), valid_end))
    return output
