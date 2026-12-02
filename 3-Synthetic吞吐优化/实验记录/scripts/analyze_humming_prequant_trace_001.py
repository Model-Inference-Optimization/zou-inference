from pathlib import Path
import json,gzip,collections,bisect,re,hashlib
R=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127');D=R/'results/humming-prequant-cohort-001/profiles'
def union(intervals):
    if not intervals:return 0.
    s,e=sorted(intervals)[0];n=0.
    for a,b in sorted(intervals)[1:]:
        if a<=e:e=max(e,b)
        else:n+=e-s;s,e=a,b
    return n+e-s

def category(name):
    lower=name.lower()
    if 'nccl' in lower:return 'collective'
    if 'phase1_register' in lower:return 'moe_fc1_external'
    if 'w4a8materializedphase2' in lower:return 'moe_fc2_external'
    if 'packet_silumoedynamic' in lower:return 'moe_packet'
    if 'humming' in lower:return 'moe_humming'
    if 'permute' in lower:return 'moe_permute'
    if 'moe' in lower:return 'moe_other'
    if 'indexer' in lower or 'mqa_logits' in lower:return 'indexer'
    if any(t in lower for t in ['sparse_mla','flashinfer','attention']):return 'attention'
    if any(t in lower for t in ['gemm','wmma','matmul']):return 'dense_gemm'
    if any(t in lower for t in ['quant','fp8','packet']):return 'quantization'
    if any(t in lower for t in ['norm','mhc']):return 'norm_mhc'
    return 'other'
def stats(kernels):
    if not kernels:return {}
    span=max(k['ts']+k['dur'] for k in kernels)-min(k['ts'] for k in kernels)
    groups=collections.defaultdict(list);times=collections.defaultdict(list)
    for k in kernels:
        c=category(k['name']);groups[c].append((k['ts'],k['ts']+k['dur']));times[c].append(k['dur'])
    intervals=[(k['ts'],k['ts']+k['dur']) for k in kernels];compute=[(k['ts'],k['ts']+k['dur']) for k in kernels if category(k['name'])!='collective'];comm=[(k['ts'],k['ts']+k['dur']) for k in kernels if category(k['name'])=='collective']
    busy=union(intervals);co=union(compute);cu=union(comm)
    return dict(kernel_count=len(kernels),span_ms=span/1000,busy_ms=busy/1000,busy_fraction=busy/span,compute_ms=co/1000,comm_ms=cu/1000,exposed_comm_ms=(busy-co)/1000,compute_comm_overlap_ms=(co+cu-busy)/1000,categories={c:dict(count=len(t),sum_ms=sum(t)/1000,union_ms=union(groups[c])/1000) for c,t in times.items()})
records=[]
for p in sorted(D.glob('humming_pq_diag01*.trace.json.gz')):
    with gzip.open(p,'rt') as f:x=json.load(f)
    ev=x['traceEvents'];anns=sorted([e for e in ev if e.get('cat')=='user_annotation' and e.get('name','').startswith('execute_context_')],key=lambda e:e['ts']);starts=[e['ts'] for e in anns]
    launches={e.get('args',{}).get('correlation'):e for e in ev if e.get('cat') in ['cuda_runtime','cuda_driver'] and e.get('ph')=='X' and e.get('args',{}).get('correlation') is not None}
    ks=[e for e in ev if e.get('cat')=='kernel' and e.get('ph')=='X'];phases=collections.defaultdict(list)
    for k in ks:
        launch=launches.get(k.get('args',{}).get('correlation'));idx=bisect.bisect_right(starts,launch['ts'])-1 if launch else -1
        if idx>=0 and launch['ts']<=anns[idx]['ts']+anns[idx]['dur']:
            phase='local_prefill' if not anns[idx]['name'].startswith('execute_context_0(') else 'local_decode'
        else:phase='outside_target_annotation'
        phases[phase].append(k)
    groups=collections.defaultdict(lambda:[0,0.])
    for k in ks:groups[k['name']][0]+=1;groups[k['name']][1]+=k['dur']
    a=dict(source=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),overall=stats(ks),annotation_counts=dict(collections.Counter('local_prefill' if not n['name'].startswith('execute_context_0(') else 'local_decode' for n in anns)),phase_kernel_stats={phase:stats(k) for phase,k in phases.items()},top_kernels=sorted([dict(name=k,count=v[0],sum_ms=v[1]/1000) for k,v in groups.items()],key=lambda z:z['sum_ms'],reverse=True)[:20])
    records.append(a)
    print(json.dumps({k:v for k,v in a.items() if k not in ['top_kernels','source','sha256'] }),flush=True)
(D/'analysis-humming-prequant-001.json').write_text(json.dumps(dict(diagnostic=True,profiler_overhead=True,phase_method='kernel launch correlation to local CPU execute annotation; local_decode may coincide with peer prefill; outside retains draft/other work',no_score_claim=True,traces=records),indent=2))
