"""Compose the existing verification-budget extension with read-only packet RPC."""
from continuous_budget_nightly import Task3ContinuousBudgetWorkerExtension
from .worker_bootstrap import snapshot

class Task3PacketBudgetWorkerExtension(Task3ContinuousBudgetWorkerExtension):
    def task3_packet_status(self):
        return snapshot()
