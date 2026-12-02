"""Fresh baseline qualification worker; no context runtime activation."""
from .gate_extension import ContextGateOnlyWorkerExtension

class ContextAliasGateWorkerExtension(ContextGateOnlyWorkerExtension):
    def context_alias_gate(self,generations=2):
        from .alias_gate import run
        return run(self,generations=generations)
