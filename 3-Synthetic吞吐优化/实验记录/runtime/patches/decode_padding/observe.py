"""CPU-only dispatch accounting; execution descriptors and tensors are unchanged."""
from collections import Counter
import ast, functools, hashlib, json, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
_STATE=None
TOTAL=Counter()
HIST=Counter()
_CURRENT=None

def begin(tensor):
    global _CURRENT
    # Already-reduced CPU tensor; no device reads or extra collectives.
    _CURRENT=(tuple(tuple(int(v) for v in row) for row in tensor.tolist()),time.monotonic_ns())

def finish(desc,state):
    global _CURRENT
    data,started=_CURRENT
    _CURRENT=None
    rows=data[0];reqs=data[5]
    true=sum(rows)
    if state is None:
        category='empty'; padded=0
    else:
        category='ragged' if getattr(state,'task3_lane_counts',()) else ('eager' if state.eager else 'graph')
        padded=sum(int(v) for v in state.num_tokens_across_dp.tolist())
    TOTAL['steps']+=1
    TOTAL[category+'_steps']+=1
    TOTAL[category+'_true_rows']+=true
    TOTAL[category+'_execution_rows']+=padded
    TOTAL[category+'_sync_cpu_ns']+=time.monotonic_ns()-started
    key=(category,rows,reqs,int(desc.num_tokens),int(desc.num_reqs),int(desc.num_ubatches),tuple(data[3]))
    HIST[key]+=1

def install(worker):
    global _STATE
    if _STATE is not None:raise RuntimeError('fresh worker required')
    pins=json.loads((HERE/'pins.json').read_text())
    for name,digest in pins.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise RuntimeError('padding observer source drift: '+name)
    from balanced_k4_20261115 import ragged_overlay as ragged
    from balanced_k4_20261115.overlay import eligible
    if not eligible(worker.vllm_config) or ragged._STATE is not None:raise RuntimeError('install before parent initialization')
    original_node=ragged.transformed_node
    def transformed_node():
        node=original_node()
        matches=[i for i,n in enumerate(node.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='num_tokens_across_dp_full' for t in n.targets)]
        if len(matches)!=1:raise RuntimeError('unique post-agreement observation point required')
        node.body.insert(matches[0]+1,ast.parse('_c64_padding_begin(tensor)').body[0])
        return node
    ragged.transformed_node=transformed_node
    original=ragged.compiled_sync
    def factory(namespace,sync_cls):
        namespace['_c64_padding_begin']=begin
        native=original(namespace,sync_cls)
        @functools.wraps(native)
        def sync(*args,**kwargs):
            desc,state=native(*args,**kwargs)
            finish(desc,state)
            return desc,state
        sync._c64_padding_observed=True
        return sync
    ragged.compiled_sync=factory
    _STATE={'installed':True,'cpu_observer_only':True,'extra_collectives':0,'descriptors_unchanged':True,'pins':pins}
    return _STATE

def status():
    hist=[{'mode':k[0],'real_rows':k[1],'real_requests':k[2],'local_execution_rows':k[3],'local_execution_requests':k[4],'lanes':k[5],'max_query_lengths':k[6],'steps':n} for k,n in HIST.most_common()]
    return {'installation':_STATE,'totals':dict(TOTAL),'histogram':hist,'time_unit':'ns; CPU agreement tail, not GPU execution time'}
