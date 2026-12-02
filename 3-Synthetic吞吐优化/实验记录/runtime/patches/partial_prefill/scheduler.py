"""Opt-in partial-cohort quota cap; original scheduler and token accounting."""
from balanced_k4_20261115.scheduler import BalancedK4Scheduler
from balanced_k4_20261115 import base_scheduler
from .coordinator import PartialPrefillCoordinator
base_scheduler.SharedCoordinator=PartialPrefillCoordinator
class PartialPrefillScheduler(BalancedK4Scheduler):
    pass
