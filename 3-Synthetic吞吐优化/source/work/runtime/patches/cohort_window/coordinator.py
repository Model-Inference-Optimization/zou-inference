"""Extend only bounded cohort age; retain the existing four-peer protocol."""
import os
from balanced_k4_20261115.coordinator import BalancedCohortCoordinator
class ExtendedCohortCoordinator(BalancedCohortCoordinator):
    def __init__(self,*args,**kwargs):
        ms=float(os.environ["SYN_COHORT_MAX_WAIT_MS"])
        if not 0<=ms<=60000:raise ValueError("Unreviewed cohort cap")
        if kwargs.get("policy")!="wall_cohort":raise ValueError("Wall cohort required")
        super().__init__(*args,**kwargs)
        self.max_wait_ns=int(ms*1_000_000)
