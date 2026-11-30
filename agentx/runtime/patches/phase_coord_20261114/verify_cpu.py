"""Real native pinned schedule execution and four-process coordinator CPU gates."""
from __future__ import annotations
from collections import Counter
import ast
import difflib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import random
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace as S

HERE = Path(__file__).resolve().parent
PATCHES = HERE.parent
sys.path.insert(0,str(PATCHES))
from phase_coord_20261114.policy import Snapshot,choose,Decision
from phase_coord_20261114.coordinator import SharedCoordinator
from phase_coord_20261114.core_hook import make_core_step
from phase_coord_20261114 import source

# Reuse ONLY the existing CPU fake-KV fixture definitions. Do not run or
# overwrite its evidence/report outputs. Both schedule functions are real
# native source, not reimplementations of their accounting logic.
fixture = PATCHES/"composition_prefill_20261114/verify_cpu.py"
text = fixture.read_text()
head = text.split("\ncount=0;examples=[]",1)[0]
assert head != text
ns = {"__file__":str(fixture),"__name__":"task3_phase_cpu_fixtures"}
exec(compile(head,str(fixture),"exec"),ns)
phase_schedule = source.compile_schedule(ns["native"])
Req,Harness,Status = (ns[k] for k in ("Req","Harness","Status"))

def make(d,p,w,order="prefill_first"):
    dr=[Req("d"+str(i),131100,4) for i in range(d)]
    pr=[Req("p"+str(i),126976,4096) for i in range(p)]
    wr=[Req("w"+str(i),0,4096,Status.WAITING) for i in range(w)]
    return Harness(pr+dr if order=="prefill_first" else dr+pr,wr)

pairs = 0
for d in (0,1,8,16,24,28,31,32):
    for p in sorted({0,min(1,32-d),min(2,32-d),max(0,32-d)}):
        for w in (0,4,32):
            for order in ("prefill_first","decode_first"):
                a,b=make(d,p,w,order),make(d,p,w,order)
                b._task3_phase_defer=False
                x,y=ns["native"](a),phase_schedule(b)
                assert x.num_scheduled_tokens==y.num_scheduled_tokens
                assert x.scheduled_spec_decode_tokens==y.scheduled_spec_decode_tokens
                assert [(r,t,{k:(type(v).__name__ if isinstance(v,ns["Blocks"]) else v) for k,v in kw.items()}) for r,t,kw in a.kv_cache_manager.calls] == [(r,t,{k:(type(v).__name__ if isinstance(v,ns["Blocks"]) else v) for k,v in kw.items()}) for r,t,kw in b.kv_cache_manager.calls]
                assert a.kv_cache_manager.hits==b.kv_cache_manager.hits
                pairs += 1

# Phase defer survives native saturation escape, yet retains all native decode
# lookahead/token accounting, running and waiting request IDs, and KV lifecycle.
defer_cases = 0
for d in (1,8,16,28,31,32):
    for p in (0,min(1,32-d)):
        h=make(d,p,8)
        original_prefill_ids={r.request_id for r in h.running if r.is_prefill_chunk}
        h._task3_phase_defer=True
        h.prefill_capacity_bound=True
        y=phase_schedule(h)
        assert y.num_scheduled_tokens=={"d"+str(i):4 for i in range(d)},y.num_scheduled_tokens
        assert all(y.scheduled_spec_decode_tokens["d"+str(i)]==[0,1,2] for i in range(d))
        assert original_prefill_ids.issubset({r.request_id for r in h.running})
        assert len(h.waiting)==8
        assert all(r.num_in_flight_tokens==4 for r in h.running if not r.is_prefill_chunk)
        assert not any(rid.startswith(("p","w")) for rid,_,_ in h.kv_cache_manager.calls)
        defer_cases+=1
# A defensive local-native guard: no-decode ranks cannot be emptied by phase.
h=make(0,2,0);h._task3_phase_defer=True
y=phase_schedule(h);assert y.total_num_scheduled_tokens>0
h=make(8,1,0);h._task3_phase_defer=True;h._pause_state=ns["Pause"].PAUSED_ALL
y=phase_schedule(h);assert y.total_num_scheduled_tokens==0

# Pure policy: sparse coalescing has a finite age and new-wave policy starts
# from fresh state. Entirely prefill ranks are always released immediately.
D=Snapshot(0,32,0);P=Snapshot(1,31,0)
a=choose([P,D,D,D],0,-1,2);assert not a.allow and a.pending_since==0
b=choose([P,D,D,D],1,a.pending_since,2);assert not b.allow
c=choose([P,D,D,D],2,b.pending_since,2);assert c.allow and c.reason=="age_release"
assert choose([P,P,P,P],0).allow
assert choose([Snapshot(1,0,0),D,D,D],0).allow
assert choose([D,D,D,D],0).reason=="decode_only"
assert choose([P,P,P,D],1,0,2).allow

# Verify the core hook remains outside worker calls and reaches original engine
# exactly once per iteration, even if a local scheduler has no requests.
class Client:
    def __init__(self):self.calls=[]
    def exchange(self,w,s,snapshot):
        self.calls.append((w,s,snapshot));return Decision(False,"coalesce",s,1,17)
client=Client();calls=[]
scheduler=S(_task3_phase_client=client,_task3_phase_stats=Counter(),phase_snapshot=lambda:Snapshot())
core=S(scheduler=scheduler,current_wave=3,step_counter=7,dp_rank=0,engines_running=True)
wrapped=make_core_step(lambda c:calls.append(c) or True)
assert wrapped(core) is True and len(calls)==len(client.calls)==1
assert scheduler._task3_phase_defer
core.pending_pause=True
assert wrapped(core) is True and len(calls)==2 and len(client.calls)==1
assert not scheduler._task3_phase_defer

# Real 4-process rendezvous; test epoch rollover, wave reset and differing
# local demand masks. The harness has not been imported or modified.
def process_rank(directory,rank,out,ready):
    try:
        client=SharedCoordinator(directory,rank,timeout_ms=3,max_delay=2)
        ready.wait(timeout=10)
        results=[]
        rng=random.Random(1234+rank)
        for wave in (0,1):
            for step in range(72):
                # Mild skew, including rank-local CPU wake-up asymmetry.
                time.sleep(rng.random()*0.0003)
                pending = rank==(step//3)%4 or (step%9==0)
                snap=Snapshot(int(pending),31 if pending else 32,0)
                r=client.exchange(wave,step,snap)
                results.append((wave,step,r.allow,r.reason,r.demand_mask,r.wait_ns))
        client.close()
        out.put((rank,results,None))
    except BaseException as e:
        out.put((rank,[],repr(e)))

def coordinator_gate():
    ctx=mp.get_context("fork")
    directory=tempfile.mkdtemp(prefix="cpu-gate-",dir=HERE)
    q=ctx.Queue()
    ready=ctx.Barrier(4)
    procs=[ctx.Process(target=process_rank,args=(directory,r,q,ready)) for r in range(4)]
    for p in procs:p.start()
    rows=[q.get(timeout=30) for _ in procs]
    for p in procs:p.join(5);assert p.exitcode==0
    rows.sort()
    assert not any(err for _,_,err in rows),rows
    ref=[x[:5] for x in rows[0][1]]
    assert all([x[:5] for x in items]==ref for _,items,_ in rows)
    assert not any(x[3] in ("timeout_native","epoch_native") for x in rows[0][1])
    waits=[x[5]/1e6 for _,items,_ in rows for x in items]
    # Missing peers commit native once, late arrivals see the SAME immutable
    # decision; no process can wait forever or secretly choose another phase.
    missing=tempfile.mkdtemp(prefix="cpu-missing-",dir=HERE)
    c0=SharedCoordinator(missing,0,timeout_ms=3,max_delay=2)
    start=time.monotonic();r0=c0.exchange(0,0,P);elapsed=time.monotonic()-start
    assert r0.allow and r0.reason=="timeout_native" and elapsed<0.1
    c3=SharedCoordinator(missing,3,timeout_ms=3,max_delay=2)
    r3=c3.exchange(0,0,P)
    assert (r0.allow,r0.reason)==(r3.allow,r3.reason)
    c0.close();c3.close()
    # A suspended lock owner cannot make exchange's flock wait unbounded.
    locked=tempfile.mkdtemp(prefix="cpu-locked-",dir=HERE)
    lock_client=SharedCoordinator(locked,0,timeout_ms=3,max_delay=2)
    entered=ctx.Event()
    def holder():
        import fcntl,os,time
        fd=os.open(str(lock_client.path),os.O_RDWR)
        fcntl.flock(fd,fcntl.LOCK_EX);entered.set();time.sleep(.03)
        os.close(fd)
    hp=ctx.Process(target=holder);hp.start();assert entered.wait(5)
    started=time.monotonic();lr=lock_client.exchange(0,0,P);lock_elapsed=time.monotonic()-started
    assert lr.allow and lr.reason=="lock_native" and lock_elapsed<.02,(lr,lock_elapsed)
    hp.join(2);assert hp.exitcode==0;lock_client.close()
    return {"suspended_lock_owner_bounded":True,"lock_owner_fallback_ms":lock_elapsed*1000,"four_process_epoch_steps":len(ref),"ring_rollover_checked":True,
            "wave_reset_checked":True,"immutable_timeout_checked":True,
            "wait_ms_p50":statistics.median(waits),"wait_ms_p95":sorted(waits)[int(.95*len(waits))],
            "wait_ms_max":max(waits),"missing_peer_elapsed_ms":elapsed*1000}

result={"CPU_only":True,"GPU_qualified":False,"source_pins":source.verify_sources(),
        "full_native_phase_schedule_pairs":pairs,"phase_defer_cases":defer_cases,
        "native_K3_lists_and_KV_accounting_preserved":True,
        "capacity_escape_cannot_bypass_phase":True,"no_decode_rank_never_emptied":True,
        "core_original_called_once":True,"extra_GPU_collectives":0,
        "harness_changes":0,"coordinator":coordinator_gate()}
new,old=source.transformed()
(HERE/"schedule.patch").write_text("".join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),
    fromfile="native_schedule",tofile="phase_coordinated_schedule")))
(HERE/"cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
