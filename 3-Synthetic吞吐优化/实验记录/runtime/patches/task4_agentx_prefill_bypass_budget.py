"""Apply the decode-gated quota only on native prefill capacity bypass steps."""

from task4_agentx_decode_prefill_budget import (
    CadenceObservedScheduler,
    _DecodePrefillBudgetCore,
    account,
)


class _PrefillBypassBudgetCore(_DecodePrefillBudgetCore):
    def schedule(self, throttle_prefills=False):
        if throttle_prefills and self.prefill_capacity_bound:
            return super().schedule(throttle_prefills)
        return account.AccountedShortPrefillScheduler.schedule(self, throttle_prefills)


class PrefillBypassBudgetScheduler(CadenceObservedScheduler, _PrefillBypassBudgetCore):
    """Limit ordinary prefill only when an off-cadence step admits local decode."""
