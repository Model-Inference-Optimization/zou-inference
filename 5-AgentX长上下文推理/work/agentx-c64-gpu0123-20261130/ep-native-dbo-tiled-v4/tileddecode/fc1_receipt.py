"""Unchanged pure CPU validator from immutable canonical+FC1 composition."""
FC1_SHA='e15802e622bf8f6441c30d74dd140da552f8082acee8022625f7cc68f154184d'
def fail(ok,message):
    if not ok:raise RuntimeError(message)

def validate_fc1(data):
    fail(data.get('status')=='phase1_GPU_byte_exact_gate_passed'and data.get('extended_gate')is True,'Passed extended actual FC1 gate required')
    fail(data.get('gpu')in range(4),'FC1 gate physical GPU outside0123')
    fail(data.get('source',{}).get('generated_sha256',{}).get('phase1_register.py')==FC1_SHA,'FC1 receipt source differs')
    required={'full','partial','zero_rows','zero_input','mixed_scale','graph_live_change_1','graph_live_change_2'}
    cases=[x for x in data.get('cases',[])if x.get('source_m')==128]
    fail(len(cases)==7 and{x.get('case')for x in cases}==required and all(x.get('exact_intermediate_bytes')is True and x.get('guards')is True and x.get('invalid_rows_poison_retained')is True for x in cases),'FC1 original cases/guards/invalid poison incomplete')
    timing=[x for x in data.get('timings',[])if x.get('source_m')==128]
    fail(len(timing)==1 and timing[0].get('experts')==64 and len(timing[0].get('samples',[]))>=7,'FC1 M128 E64 timing receipt required')
    extra=[x for x in data.get('extra_checks',[])if x.get('source_m')==128]
    names={x.get('case')for x in extra}
    want={'graph_fresh_eager_1','graph_fresh_eager_2'}|{'exhaustive_tail_'+str(i)for i in range(3)}|{'two_private_streams_'+mode+'_'+str(i)for mode in('eager','graph')for i in range(2)}
    fail(want<=names and all(x.get('passed')is True for x in extra),'Full tails/fresh eager/two-stream extended receipt incomplete')
    tail={x['case']:x for x in extra if x['case'].startswith('exhaustive_tail_')}
    fail([(tail['exhaustive_tail_'+str(i)].get('validity_min'),tail['exhaustive_tail_'+str(i)].get('validity_max'))for i in range(3)]==[(0,63),(64,127),(128,128)],'All0..128 tail coverage absent')
    return True
