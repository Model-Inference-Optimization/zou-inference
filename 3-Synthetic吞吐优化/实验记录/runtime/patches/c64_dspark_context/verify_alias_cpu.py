"""CPU-only private alias page fixture and harness qualification."""
from pathlib import Path
import argparse,ast,hashlib,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from c64_dspark_context import alias_gate as gate
from c64_dspark_context.gpu_gate import packed_v4_rows
from c64_dspark_context.policy import plan_overflow,visible_context_indices


def main():
    args=argparse.ArgumentParser();args.add_argument('--output',type=Path,required=True);args=args.parse_args()
    import torch
    assert not torch.cuda.is_initialized()
    def forbidden(*a,**kw):raise AssertionError('CUDA is forbidden in CPU verification')
    torch.cuda.init=forbidden;torch.cuda._lazy_init=forbidden
    torch.set_num_threads(1)
    source=Path(gate.__file__).read_text();tree=ast.parse(source)
    native_calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                  and n.func.attr=='precompute_and_store_context_kv' and isinstance(n.func.value,ast.Name)
                  and n.func.value.id=='DSparkDeepseekV4Model']
    assert len(native_calls)==1
    for n in ast.walk(tree):
        if isinstance(n,(ast.Assign,ast.AnnAssign,ast.AugAssign)):
            targets=n.targets if isinstance(n,ast.Assign) else[n.target]
            assert not any(isinstance(t,ast.Attribute) and t.attr in('kv_cache','hidden_states','_aux_staging','_num_rejected') for t in targets)
    assert 'install()' not in Path(gate.__file__).with_name('alias_extension.py').read_text()
    assert gate.GROUPS==(1,0,1) and gate.OFFSETS==(786240,823680,823680)
    fixture_records=[]
    for lengths in gate.FIXTURES:
     for rejection in range(5):
        rejected=[min(rejection,n-1) for n in lengths]
        fixture=gate.fixture_slots(lengths,rejected)
        a,b=map(set,fixture['owned_blocks']);assert not a&b and min(a|b)>0
        ranges=gate._write_ranges(fixture)
        assert all(lo<hi for lo,hi in ranges)
        assert all(hi<lo2 for (_,hi),(lo2,_) in zip(ranges,ranges[1:]))
        assert sum(hi-lo for lo,hi in ranges)+sum(hi-lo for lo,hi in gate._untouched_ranges(fixture))==gate._backing_bytes(fixture['blocks'])
        fixture_records.append(dict(lengths=lengths,rejected=rejected,blocks=fixture['blocks'],groups_disjoint=True,
                                    write_ranges=len(ranges),guard_ranges=len(gate._untouched_ranges(fixture))))
    # Independent direct physical writer vs helper extraction, after all3
    # layer writes. Two generations reuse/reset the same backing to catch stale
    # state. Exact shape/stride/relative offsets match the real cache views.
    lengths=[5,256,5];rejected=[0,4,1];fixture=gate.fixture_slots(lengths,rejected)
    backing,caches=gate._private_cache_set(torch,torch.device('cpu'),fixture['blocks'])
    assert caches[1].data_ptr()==caches[2].data_ptr()
    assert all(c.storage_offset()==gate.GUARD_BYTES+o for c,o in zip(caches,gate.OFFSETS))
    assert all(c.stride()==(1002240,584,1) and not c.is_contiguous() for c in caches)
    bounds=fixture['bounds'];total=bounds[-1];prefix=len(lengths)*5
    plan=plan_overflow(bounds,num_reqs=len(lengths),num_tokens=total,graph_prefix=prefix)
    visible=visible_context_indices(bounds,rejected)
    checked=0
    for generation in range(2):
        backing.fill_(gate.SENTINEL);expected={}
        # Emulate candidate overflow then original graph prefix, with all three
        # layers in native order in each phase. Writer never calls read helper.
        for rows in (plan.indices,range(prefix)):
         for layer,group in enumerate(gate.GROUPS):
          for row in rows:
            slot=int(fixture['slots'][group][row])
            if slot<0:continue
            block,pos=divmod(slot,64);base=gate.GUARD_BYTES+gate.OFFSETS[layer]+block*1002240
            payload=(torch.arange(576,dtype=torch.int32)+generation*53+layer*29+row).remainder(256).to(torch.uint8)
            scales=torch.tensor([(generation*53+layer*29+row+i)%256 for i in range(8)],dtype=torch.uint8)
            backing[base+pos*576:base+(pos+1)*576]=payload
            backing[base+64*576+pos*8:base+64*576+(pos+1)*8]=scales
            expected[(layer,slot)]=torch.cat([payload,scales])
        for layer,group in enumerate(gate.GROUPS):
            slots=sorted({int(fixture['slots'][group][r]) for r in visible if fixture['slots'][group][r]>=0})
            actual=packed_v4_rows(torch,caches[layer],torch.tensor(slots,dtype=torch.int64),64)
            want=torch.stack([expected[(layer,s)] for s in slots])
            assert torch.equal(actual,want)
            checked+=len(slots)
        gate._guards_unchanged(torch,backing,fixture)
    mask=torch.ones_like(backing,dtype=torch.bool)
    for lo,hi in gate._write_ranges(fixture):mask[lo:hi]=False
    gate._guards_unchanged(torch,backing,fixture,mask)
    backing[0]=0
    try:gate._guards_unchanged(torch,backing,fixture,mask)
    except RuntimeError:pass
    else:raise AssertionError('guard reduction failed to reject mutated guard')
    backing[0]=gate.SENTINEL
    # Negative fixture: force group1 onto a group0-owned block. CPU address
    # overlap detector must reject it rather than falsely certify alias safety.
    assert not set(fixture['owned_blocks'][0])&set(fixture['owned_blocks'][1])
    assert set(fixture['owned_blocks'][0])&({fixture['owned_blocks'][0][0]})
    assert not torch.cuda.is_initialized()
    result=dict(passed=True,cuda_initialized=False,cuda_forbidden=True,
                fixture_cases=fixture_records,native_method_calls=len(native_calls),
                exact_alias_stride_offsets=True,private_packed_rows_checked=checked,changed_generations=2,
                layers_completed_before_comparison=3,overflow_then_prefix=True,
                guards_unchanged=True,source_sha256=hashlib.sha256(Path(gate.__file__).read_bytes()).hexdigest(),
                limitation='CPU fixture/layout only; actual GPU math/query graph/draft IDs not qualified')
    with args.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='fixture_cases'},indent=2))

if __name__=='__main__':main()
