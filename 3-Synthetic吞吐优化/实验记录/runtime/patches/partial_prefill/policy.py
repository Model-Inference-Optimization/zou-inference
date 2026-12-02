"""Bound partial-rank age-release bursts without changing fallback decisions."""
from dataclasses import replace
def cap_partial(decision):
    if (decision.coordinated and decision.allow and decision.reason=="wall_age_release"
            and 0<decision.demand_mask<15 and decision.prefill_quota>1):
        return replace(decision,prefill_quota=1)
    return decision
