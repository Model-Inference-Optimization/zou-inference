from balanced_k4_20261115.coordinator import BalancedCohortCoordinator
from .policy import cap_partial
class PartialPrefillCoordinator(BalancedCohortCoordinator):
    def exchange(self,wave,step,snapshot):
        return cap_partial(super().exchange(wave,step,snapshot))
