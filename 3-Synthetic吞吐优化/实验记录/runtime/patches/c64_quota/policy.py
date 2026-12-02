"""Bounded full-coverage age-release quota; control keeps exact parent result."""
from dataclasses import replace

def choose(parent, snapshots, rank, enabled=False):
    if type(enabled) is not bool:
        raise ValueError("enabled must be bool")
    if len(snapshots)!=4 or not 0<=rank<4:
        raise ValueError("Expected four ranks")
    for state in snapshots:
        if min(state.prefill,state.decode,state.waiting)<0:
            raise ValueError("Negative snapshot")
    ready=tuple(min(2,s.waiting) for s in snapshots)
    eligible=(
        parent.coordinated and parent.allow and parent.reason=="wall_age_release"
        and parent.demand_mask==15 and parent.prefill_quota>=0
        and all(x>0 for x in ready) and len(set(ready))>1 and parent.prefill_quota==min(ready)
        and not any(s.prefill or s.prefill_only for s in snapshots))
    changed=bool(enabled and eligible and ready[rank]!=parent.prefill_quota)
    result=replace(parent,prefill_quota=ready[rank]) if changed else parent
    return result,dict(ready=list(ready),eligible=bool(eligible),changed=changed,
                       parent_quota=parent.prefill_quota,quota=result.prefill_quota)
