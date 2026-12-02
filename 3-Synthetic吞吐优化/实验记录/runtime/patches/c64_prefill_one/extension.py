"""Bind B1 capacity before importing the selected parent worker chain."""
from .profile import install_profile_bindings,assert_bindings,status
install_profile_bindings()
from balanced_k4_packet_20261115.extension import BalancedK4PacketWorkerExtension
class PrefillBatchWorkerExtension(BalancedK4PacketWorkerExtension):
    def init_worker_extension(self):
        self._c64_prefill_one_profile=install_profile_bindings()
        assert_bindings()
        super().init_worker_extension()
        assert_bindings()
        state=status()
        if not state["gather_installations"] or any(
             x["installed_rows"]!=17152 or x["max_cached_bytes"]!=1024**3
             for x in state["gather_installations"]):
            raise RuntimeError("B1 parent chain did not install reviewed gather capacity")
        import json,sys
        print("[prefill-batch-capacity] "+json.dumps(state),file=sys.stderr,flush=True)
    def c64_prefill_one_status(self):
        assert_bindings()
        return status()
