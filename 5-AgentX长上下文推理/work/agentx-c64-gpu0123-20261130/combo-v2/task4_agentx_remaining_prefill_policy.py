"""CPU-only quota policy; token counts are actual remaining computation."""
MIN_PROGRESS=256
AGE_SECONDS=30.


def plan(rows,budget,long_cap,step,last_progress,now,draft_slots=0,input_budget=None,lookahead=1):
    """Return visit order and hard quotas, reserving minima before concentration.

    rows: (id,actual_remaining,arrival_time). The caller bounds budget by
    ordinary, token and input budgets, including per-request draft slots.
    Allocation/KV failure can reduce actual progress; no quota is a success claim.
    """
    assert budget>=0 and draft_slots>=0 and lookahead>=1 and len({r[0]for r in rows})==len(rows)
    input_left=budget+draft_slots*len(rows) if input_budget is None else input_budget
    if not rows:return [],{},{}
    assert all(rem>0 for _,rem,_ in rows)
    aged=[r for r in rows if now-r[2]>=AGE_SECONDS]
    lead=min(aged,key=lambda r:(r[2],r[0])) if aged else min(rows,key=lambda r:(r[1],r[2],r[0]))
    rest=sorted((r for r in rows if r[0]!=lead[0]),key=lambda r:(last_progress.get(r[0],-1),r[2],r[0]))
    fair=sorted(rows,key=lambda r:(last_progress.get(r[0],-1),0 if now-r[2]>=AGE_SECONDS else 1,r[2],r[0]))
    if aged:
        # The oldest aged request retains its floor even when others have debt.
        fair=[lead,*[r for r in fair if r[0]!=lead[0]]]
    quotas={r[0]:0 for r in rows};left=budget
    for rid,remaining,_ in fair:
        cap=min(remaining,long_cap) if long_cap>0 else remaining
        floor=min(MIN_PROGRESS+lookahead-1,cap)
        if left>=floor and input_left>=floor+draft_slots:
            quotas[rid]=floor;left-=floor;input_left-=floor+draft_slots
    priority=[lead,*sorted(rest,key=lambda r:(0 if now-r[2]>=AGE_SECONDS else 1,r[2] if now-r[2]>=AGE_SECONDS else r[1],r[2],r[0]))]
    for rid,remaining,_ in priority:
        if not quotas[rid]:continue
        cap=min(remaining,long_cap) if long_cap>0 else remaining
        extra=min(left,input_left,cap-quotas[rid]);quotas[rid]+=extra;left-=extra;input_left-=extra
    return [r[0]for r in priority],quotas,dict(lead=lead[0],aged_lead=bool(aged),
        eligible=len(rows),budget=budget,planned=sum(quotas.values()),
        minima=sum(quotas[rid]>=min(MIN_PROGRESS,rem,long_cap or rem)for rid,rem,_ in rows),
        unscheduled_minima=sum(quotas[rid]==0 for rid,_,_ in rows),unassigned=left,step=step)
