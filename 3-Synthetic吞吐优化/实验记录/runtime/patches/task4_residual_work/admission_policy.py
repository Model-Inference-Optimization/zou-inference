"""CPU policy: residual prefill work, bounded reordering and decode protection."""
import math

def plain_waiter(request):
    return (getattr(getattr(request, "status", None), "name", None) == "WAITING"
            and not request.num_computed_tokens
            and not getattr(request, "num_preemptions", 0)
            and not getattr(request, "resumable", False)
            and not getattr(request, "mm_features", None)
            and not getattr(request, "lora_request", None)
            and getattr(request, "prompt_embeds", None) is None
            and getattr(request, "pooling_params", None) is None)

def residual(request, probe):
    length = int(request.num_prompt_tokens)
    hit = max(0, int(probe(request)))
    limit = getattr(request, "get_max_cache_hit_length", None)
    if limit is not None:
        hit = min(hit, max(0, int(limit())))
    hit = min(hit, max(0, length - 1))
    return max(1, length - hit)

def plan_waiting(head, probe, now, starvation_s=30.):
    """Sort only contiguous plain WAITING segments; all barriers stay fixed.

    Older requests are promoted after a bounded wall-clock wait. Between
    promotions, finish the least remaining local prefill first. No allocator,
    cache refs, hit counters, request payloads or output targets are modified.
    """
    if not math.isfinite(now) or starvation_s <= 0:
        raise ValueError("Invalid policy clock/age limit")
    head = list(head)
    order = list(range(len(head)))
    costs = {}
    start = 0
    while start < len(head):
        if not plain_waiter(head[start]):
            start += 1
            continue
        end = start + 1
        while end < len(head) and plain_waiter(head[end]):
            end += 1
        for i in range(start, end):
            costs[i] = residual(head[i], probe)
        def score(i):
            age = max(0., now - float(head[i].arrival_time))
            if age >= starvation_s:
                return (0, float(head[i].arrival_time), i)
            return (1, costs[i], i)
        order[start:end] = sorted(range(start, end), key=score)
        start = end
    return [head[i] for i in order], costs, order

def scheduling_need(request):
    return max(0, int(request.num_tokens_with_spec)
               + int(request.num_output_placeholders)
               - int(request.num_computed_tokens))

def is_prefill(request):
    return request.num_computed_tokens < request.num_prompt_tokens

def protected_prefill_cap(running, waiting_costs, budget, block_size, draft_slots=0):
    """Leave a runnable short waiter room without shrinking homogeneous batches.

    Only engage when a waiting prefill can fit in half this step's input budget
    and a running prefill would otherwise consume it. Decode reservations use
    their actual scheduled token demand, including draft/async placeholders.
    """
    prefill = [r for r in running if is_prefill(r) and scheduling_need(r)]
    if not prefill or not waiting_costs or budget <= block_size:
        return 0
    decode = sum(scheduling_need(r) for r in running if not is_prefill(r))
    available = max(0, budget - decode - max(0, draft_slots))
    short = min(waiting_costs)
    if short > available // 2 or available < 2 * block_size:
        return 0
    reserve = max(block_size, short + max(0, draft_slots))
    if reserve > available // 2:
        return 0
    share = (available - reserve) // len(prefill)
    cap = (share // block_size) * block_size
    if cap < block_size or not any(scheduling_need(r) > cap for r in prefill):
        return 0
    return cap
