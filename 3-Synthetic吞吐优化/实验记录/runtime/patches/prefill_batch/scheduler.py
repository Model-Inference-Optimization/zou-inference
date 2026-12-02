"""Selected K4/30s scheduler with B4 capacity; original schedule math."""
from .profile import install_profile_bindings,install_scheduler_bindings,assert_bindings,status
install_profile_bindings()
from balanced_k4_20261115 import base_scheduler
install_scheduler_bindings(base_scheduler)
from cohort_window.scheduler import ExtendedCohortScheduler
assert_bindings()
class PrefillBatchScheduler(ExtendedCohortScheduler):
    pass
