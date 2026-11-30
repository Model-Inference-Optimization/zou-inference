from .scheduler_logic import TelemetryMixin
from .routing import verify_upstream
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

class WorkloadAsyncScheduler(TelemetryMixin, AsyncScheduler):
    def __init__(self, *args, **kwargs):
        verify_upstream()
        super().__init__(*args, **kwargs)
