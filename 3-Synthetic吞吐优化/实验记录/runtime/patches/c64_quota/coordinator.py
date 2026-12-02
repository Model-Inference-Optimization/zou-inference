"""Read committed parent epoch under the same flock; no new rendezvous protocol."""
from pathlib import Path
import hashlib,json,os,time
from collections import Counter
from cohort_window.coordinator import ExtendedCohortCoordinator
from balanced_k4_20261115 import coordinator as native
from phase_coord_20261114.policy import Snapshot
from .policy import choose
HERE=Path(__file__).resolve().parent

def verify_sources():
    data=json.loads((HERE/"source-manifest.json").read_text())
    for path,want in data["files"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=want:
            raise RuntimeError("C64 quota source drift: "+path)
    return data

class QuotaCoordinator(ExtendedCohortCoordinator):
    def __init__(self,*args,**kwargs):
        verify_sources()
        value=os.environ.get("SYN_C64_OWN_QUOTA","0")
        if value not in ("0","1"):
            raise ValueError("SYN_C64_OWN_QUOTA must be0or1")
        self.own_quota=value=="1"
        self.quota_stats=Counter()
        self.last_release=None
        super().__init__(*args,**kwargs)
        if self.policy!="wall_cohort" or self.max_wait_ns!=30000000000:
            raise RuntimeError("Quota experiment retains exact selected30s cohort")

    def exchange(self,wave,step,snapshot):
        self.last_release=None
        parent=super().exchange(wave,step,snapshot)
        if not (parent.allow and parent.coordinated and parent.demand_mask):
            return parent
        # Parent already owns the decision. Re-read only the same fully committed
        # four-rank epoch and never synthesize state when lock/epoch checks fail.
        if not self._acquire(time.monotonic_ns()+self.timeout_ns):
            self.quota_stats["observation_lock_miss"]+=1
            return parent
        states=None
        try:
            offset=native.HEADER.size+(step%native.RING)*native.SLOT_BYTES
            slot=native.SLOT.unpack_from(self.mem,offset)
            if (slot[:2]==(wave,step) and slot[2]==15 and slot[3]==1
                    and native.REASONS[slot[6]]==parent.reason
                    and slot[7]==parent.demand_mask):
                states=tuple(Snapshot(*native.RANK.unpack_from(
                    self.mem,offset+native.SLOT.size+r*native.RANK.size)) for r in range(4))
        finally:
            import fcntl
            fcntl.flock(self.fd,fcntl.LOCK_UN)
        if states is None:
            self.quota_stats["observation_epoch_miss"]+=1
            return parent
        result,details=choose(parent,states,self.rank,self.own_quota)
        self.quota_stats["eligible_release" if details["eligible"] else "other_release"]+=1
        self.quota_stats["changed_rank_quota"]+=int(details["changed"])
        self.last_release=dict(wave=wave,step=step,rank=self.rank,mode="candidate" if self.own_quota else "control",
            reason=parent.reason,demand_mask=parent.demand_mask,coordinated=parent.coordinated,
            states=[dict(prefill=s.prefill,decode=s.decode,waiting=s.waiting) for s in states],**details)
        return result
