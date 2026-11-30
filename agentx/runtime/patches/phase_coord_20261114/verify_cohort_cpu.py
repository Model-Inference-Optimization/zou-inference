"""CPU gates for wall-cohort policy; no model, GPU, service or harness changes."""
from __future__ import annotations
import json
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from phase_coord_20261114.policy import Snapshot,choose
from phase_coord_20261114.cohort_policy import choose_cohort
from phase_coord_20261114.coordinator import SharedCoordinator

D=Snapshot(0,32,0);P=Snapshot(1,31,0)
base=10_000_000_000
# Sparse/high-decode demand survives far beyond two steps; real wall age then
# bounds it. Larger mask and lighter decode backlog reduce the same deadline.
r=choose_cohort([P,D,D,D],0,-1,500_000_000,base)
assert not r.allow and r.pending_since==base
r=choose_cohort([P,D,D,D],10,base,500_000_000,base+100_000_000)
assert not r.allow
r=choose_cohort([P,D,D,D],50,base,500_000_000,base+500_000_000)
assert r.allow and r.reason=='wall_age_release'
assert choose_cohort([P,P,P,D],1,base,500_000_000,base+200_000_000).allow
assert choose_cohort([Snapshot(1,4,0),Snapshot(0,4,0),Snapshot(0,4,0),Snapshot(0,4,0)],1,
                     base,500_000_000,base+10_000_000).allow
assert choose_cohort([P,P,P,P],0,-1,1_000_000_000,base).allow
assert choose_cohort([Snapshot(1,0,0),D,D,D],0,-1,1_000_000_000,base).allow
# Varying noninteger occupancy feeds a continuous time target; no fixed
# microbatch count or two-step requirement is part of this policy.
assert not choose_cohort([P,D,D,D],100,base,1_000_000_000,base+900_000_000).allow
assert choose_cohort([P,D,D,D],101,base,1_000_000_000,base+1_000_000_000).allow

# Toy arrival process: not throughput evidence. It records whether the policy
# can reduce distinct global mixed phases for staggered prefills at all.
def simulate(mode,cap_ms=100):
    pending=[0]*4;first=-1;phases=0;cohort_sizes=[];defers=0;max_age=0
    ages={}
    arrivals=0
    for step in range(500):
        now=base+step*4_000_000
        # 80 staggered prefills: one arrival every20ms, ranks rotate.
        if step<400 and step%5==0:
            rank=(step//5)%4;pending[rank]+=1;ages.setdefault(rank,now);arrivals+=1
        states=[Snapshot(int(bool(n)),31 if n else 32,0) for n in pending]
        if mode=='native':allow=True
        elif mode=='steps':
            decision=choose(states,step,first,2);allow=decision.allow;first=decision.pending_since
        else:
            decision=choose_cohort(states,step,first,int(cap_ms*1e6),now)
            allow=decision.allow;first=decision.pending_since
        if any(pending):
            if allow:
                phases+=1;cohort_sizes.append(sum(bool(n) for n in pending))
                max_age=max(max_age,max(now-ages[r] for r,n in enumerate(pending) if n))
                for rank in range(4):pending[rank]=0
                ages={}
            else:defers+=1
    assert not any(pending)
    return {'mode':mode,'cap_ms':cap_ms,'synthetic_arrivals':arrivals,
            'distinct_mixed_phases':phases,'deferred_decode_steps':defers,
            'average_pending_ranks_per_release':sum(cohort_sizes)/len(cohort_sizes),
            'max_synthetic_wait_ms':max_age/1e6}


def rank_process(directory,rank,out,ready):
    try:
        client=SharedCoordinator(directory,rank,timeout_ms=3,policy='wall_cohort',max_wait_ms=100)
        ready.wait(timeout=5)
        rows=[]
        masks=[1,1,3,7,15]+[1]*24+[15]
        for step,mask in enumerate(masks):
            snap=P if mask&(1<<rank) else D
            r=client.exchange(0,step,snap)
            rows.append((r.allow,r.reason,r.demand_mask))
            time.sleep(.005)
        assert any(reason=='wall_age_release' for allow,reason,mask in rows)
        assert rows[4][0] and rows[-1][0]
        client.close();out.put((rank,rows,None))
    except BaseException as e:out.put((rank,[],repr(e)))


def main():
    directory=tempfile.mkdtemp(prefix='wall-cohort-',dir=HERE)
    ctx=mp.get_context('fork');q=ctx.Queue();ready=ctx.Barrier(4)
    ps=[ctx.Process(target=rank_process,args=(directory,r,q,ready)) for r in range(4)]
    for p in ps:p.start()
    rows=[q.get(timeout=15) for p in ps]
    for p in ps:p.join(3);assert p.exitcode==0
    rows.sort();assert not any(err for _,_,err in rows),rows
    assert all(items==rows[0][1] for _,items,_ in rows)
    assert not any(reason in ('timeout_native','epoch_native','lock_native') for _,reason,_ in rows[0][1])
    result={'CPU_only':True,'GPU_qualified':False,'default_policy_unchanged':'steps/2',
            'wall_policy_opt_in':'TASK3_PHASE_POLICY=wall_cohort',
            'cap_env':'TASK3_PHASE_MAX_WAIT_MS','cap_range_ms':[0,1000],
            'default_wall_cap_ms':100,'sync_timeout_ms':3,
            'decode_backlog_and_mask_dynamic_age':True,
            'immediate_all_rank_and_prefill_only_release':True,
            'bounded_wall_age_500ms_and1000ms_checked':True,
            'four_process_agreed_epochs':len(rows[0][1]),
            'cohort_decisions':rows[0][1],
            'synthetic_arrival_simulation_not_performance':[simulate('native'),simulate('steps'),simulate('wall'),simulate('wall',500)]}
    (HERE/'wall-cohort-cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
