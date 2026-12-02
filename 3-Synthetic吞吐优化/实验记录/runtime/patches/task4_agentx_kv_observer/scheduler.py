"""Use the accounted short-prefill scheduler with opt-in KV lookup evidence."""

from task4_short_prefill_accounting.scheduler import AccountedShortPrefillScheduler

from .observe import install


class ObservedKVScheduler(AccountedShortPrefillScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        install(self)

