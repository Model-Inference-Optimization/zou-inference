"""Single-node, bounded CPU rendezvous before engine scheduling.

No torch/NCCL calls. No worker-side synchronization. A timeout commits one
immutable native/fail-open decision for that epoch. Native DP dummy passes,
wave starts/ends and collective ordering are unchanged.
"""
from __future__ import annotations
import fcntl
import mmap
import os
from pathlib import Path
import struct
import time
from .phase_policy import Decision, REASONS, Snapshot, choose

MAGIC = b"T3K4BNQ1"
WORLD = 4
RING = 64
HEADER = struct.Struct("<8sIIqqq")  # magic, world, ring, last wave/step, pending age
SLOT = struct.Struct("<qqIIqqii")  # wave,step,mask,result,created,finished,reason,demand
RANK = struct.Struct("<iii4x")
SLOT_BYTES = SLOT.size + WORLD * RANK.size
BYTES = HEADER.size + RING * SLOT_BYTES

class BalancedCohortCoordinator:
    def __init__(self, directory, rank, timeout_ms=3.0, max_delay=2, policy="steps", max_wait_ms=100.0):
        if not 0 <= rank < WORLD or not 0 < timeout_ms <= 1000 or not 0 <= max_delay <= 32:
            raise ValueError("unreviewed coordinator limits")
        if policy not in ("steps","wall_cohort") or not 0 <= max_wait_ms <= 10000:
            raise ValueError("unreviewed coalescing policy")
        self.policy = policy
        self.max_wait_ns = int(max_wait_ms*1_000_000)
        # Separate schema tags prevent ranks using different policy modes from
        # treating a step age as a nanosecond timestamp, or vice versa.
        self.magic = MAGIC if policy == "steps" else b"T3K4BNQ2"
        self.rank = rank
        self.timeout_ns = int(timeout_ms * 1_000_000)
        self.max_delay = max_delay
        self.path = Path(directory) / "phase-state.bin"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        try:
            if os.fstat(self.fd).st_size == 0:
                os.ftruncate(self.fd, BYTES)
                os.pwrite(self.fd, HEADER.pack(self.magic, WORLD, RING, -1, -1, -1), 0)
                # New slots must not alias the first real wave=0,step=0.
                for i in range(RING):
                    os.pwrite(self.fd, SLOT.pack(-1,-1,0,0,0,0,0,0), HEADER.size+i*SLOT_BYTES)
            if os.fstat(self.fd).st_size != BYTES:
                raise RuntimeError("phase coordinator file size drift")
            self.mem = mmap.mmap(self.fd, BYTES, access=mmap.ACCESS_WRITE)
            if HEADER.unpack_from(self.mem)[:3] != (self.magic, WORLD, RING):
                raise RuntimeError("phase coordinator schema mismatch")
        finally:
            fcntl.flock(self.fd, fcntl.LOCK_UN)

    def close(self):
        self.mem.close()
        os.close(self.fd)

    def _acquire(self, deadline_ns):
        while True:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                if time.monotonic_ns() >= deadline_ns:
                    return False
                time.sleep(0.00005)

    def _exchange(self, wave, step, snapshot):
        if wave < 0 or step < 0:
            raise ValueError("negative engine epoch")
        began = time.monotonic_ns()
        offset = HEADER.size + (step % RING) * SLOT_BYTES
        epoch = (wave, step)
        submitted = False
        polls = 0
        while True:
            if not self._acquire(began+self.timeout_ns):
                # A suspended/crashed peer must not pin this process inside
                # flock. Native-forward semantics are safe even if this rare
                # emergency fallback cannot atomically publish a shared phase.
                return Decision(True,"lock_native",-1,0,
                                time.monotonic_ns()-began,False)
            try:
                slot = SLOT.unpack_from(self.mem, offset)
                sw, ss, mask, result, created, finished, reason, demand = slot
                if (sw, ss) > epoch:
                    return Decision(True, "epoch_native", -1, 0,
                                    time.monotonic_ns()-began, False)
                if (sw, ss) != epoch:
                    mask, result, created, finished, reason, demand = 0,0,time.monotonic_ns(),0,0,0
                    SLOT.pack_into(self.mem, offset, wave, step, mask, result, created, finished, reason, demand)
                if not submitted:
                    RANK.pack_into(self.mem, offset+SLOT.size+self.rank*RANK.size,
                                   snapshot.prefill, snapshot.decode, snapshot.waiting)
                    mask |= 1 << self.rank
                    SLOT.pack_into(self.mem, offset, wave,step,mask,result,created,finished,reason,demand)
                    submitted = True
                if result:
                    return Decision(result == 1, REASONS[reason], -1, demand,
                                    time.monotonic_ns()-began,
                                    REASONS[reason] not in ("timeout_native", "epoch_native"))
                now = time.monotonic_ns()
                if mask == (1 << WORLD)-1:
                    header = HEADER.unpack_from(self.mem)
                    previous_epoch = header[3:5]
                    old_pending = header[5] if header[3] == wave else -1
                    if previous_epoch >= epoch:
                        decision = Decision(True,"epoch_native",-1,0,coordinated=False)
                    else:
                        states = [Snapshot(*RANK.unpack_from(self.mem, offset+SLOT.size+r*RANK.size))
                                  for r in range(WORLD)]
                        if self.policy == "wall_cohort":
                            from .policy import choose_cohort
                            decision = choose_cohort(states,step,old_pending,self.max_wait_ns,now)
                        else:
                            decision = choose(states,step,old_pending,self.max_delay)
                    if previous_epoch < epoch:
                        HEADER.pack_into(self.mem,0,self.magic,WORLD,RING,wave,step,decision.pending_since)
                    result = 1 if decision.allow else 2
                    reason, demand = REASONS.index(decision.reason), decision.demand_mask
                    SLOT.pack_into(self.mem,offset,wave,step,mask,result,created,now,reason,demand)
                elif now-created >= self.timeout_ns:
                    # First timeout wins. A late rank reads this same decision;
                    # there is no partially committed distributed phase.
                    reason = REASONS.index("timeout_native")
                    SLOT.pack_into(self.mem,offset,wave,step,mask,1,created,now,reason,0)
                    result, demand = 1,0
                if result:
                    return Decision(result == 1, REASONS[reason], -1, demand,
                                    time.monotonic_ns()-began,
                                    REASONS[reason] not in ("timeout_native", "epoch_native"))
            finally:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            # Bounded CPU wait only. No busy GPU kernels or device allocations.
            polls += 1
            time.sleep(0.00005 if polls < 8 else 0.0002)


    def exchange(self,wave,step,snapshot):
        from .policy import QuotaDecision,admission_quota
        d=self._exchange(wave,step,snapshot)
        q=-1
        if not d.allow:
            q=0
        elif d.coordinated:
            # Read only a fully committed epoch. Late/missing ranks retain the
            # exact native fallback; never turn a partial rendezvous into quota.
            deadline=time.monotonic_ns()+self.timeout_ns
            if self._acquire(deadline):
                try:
                    offset=HEADER.size+(step%RING)*SLOT_BYTES
                    slot=SLOT.unpack_from(self.mem,offset)
                    if slot[:2]==(wave,step) and slot[2]==(1<<WORLD)-1 and slot[3]==1:
                        states=[Snapshot(*RANK.unpack_from(self.mem,offset+SLOT.size+r*RANK.size)) for r in range(WORLD)]
                        q=admission_quota(states,self.rank)
                finally:
                    fcntl.flock(self.fd,fcntl.LOCK_UN)
        return QuotaDecision(d.allow,d.reason,d.pending_since,d.demand_mask,
                             d.wait_ns,d.coordinated,q)

class ExtendedCohortCoordinator(BalancedCohortCoordinator):
    def __init__(self,*args,**kwargs):
        ms=float(os.environ['SYN_COHORT_MAX_WAIT_MS'])
        if ms!=30000 or kwargs.get('policy')!='wall_cohort':
            raise RuntimeError('Candidate pins 30s wall-cohort policy')
        super().__init__(*args,**kwargs)
        self.max_wait_ns=int(ms*1_000_000)
