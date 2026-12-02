"""CPU-only visibility, exact native control-flow and indexing qualification."""
from pathlib import Path
from types import SimpleNamespace as S
import argparse, ast, hashlib, inspect, itertools, json, random, sys

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent))
from c64_dspark_context.policy import plan_overflow, visible_context_indices, KEEP
from c64_dspark_context import runtime


def extract_native(torch):
    path = runtime.SOURCE_ROOT / 'v1/worker/gpu/spec_decode/dflash/speculator.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DFlashSpeculator')
    names = {'_prepare_graph_replay','_store_hidden_states','_precompute_context_kv','_prepare_graph_forward','_num_graph_context_tokens'}
    ns = {'torch':torch,'Any':object,'InputBatch':object}
    for n in cls.body:
        if isinstance(n, ast.FunctionDef) and n.name in names:
            exec(compile(ast.fix_missing_locations(ast.Module(body=[n],type_ignores=[])),str(path),'exec'),ns)
    assert names <= ns.keys()
    return ns


def main():
    parser = argparse.ArgumentParser();parser.add_argument('--output', type=Path, required=True);a=parser.parse_args()
    import torch
    import numpy as np
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    pins = runtime.check_source_pins()
    rng = random.Random(731)
    dimensions=0; vectors=0; visible_count=0
    for lengths in itertools.chain(itertools.product([1,5,127,128,129,132,256,4100],repeat=2),
                                   ([rng.randint(1,300) for _ in range(rng.randint(1,20))] for _ in range(240))):
        bounds=[0]
        for x in lengths:bounds.append(bounds[-1]+x)
        if bounds[-1]>8576:continue
        for graph_rows in sorted({1,min(5*len(lengths),bounds[-1]-1),min(160,bounds[-1]-1),bounds[-1]//2}):
            if not 0<=graph_rows<bounds[-1]:continue
            try:p=plan_overflow(bounds,num_reqs=len(lengths),num_tokens=bounds[-1],graph_prefix=graph_rows)
            except ValueError:continue
            dimensions+=1
            candidates=set(range(graph_rows))|set(p.indices)
            assert len(p.indices)==len(set(p.indices)) and sorted(p.indices)==list(p.indices)
            assert all(graph_rows<=i<bounds[-1] for i in p.indices)
            assert p.saved_rows>0
            for rep in range(12):
                rejects=[rng.randint(0,min(4,n-1)) for n in lengths]
                expected=visible_context_indices(bounds,rejects)
                # Independent position-based simulation of block-anchored SWA.
                oracle=set()
                for start,end,rejected in zip(bounds,bounds[1:],rejects):
                    anchor=end-rejected
                    for query_pos in range(anchor,anchor+4):
                        for key in range(start,anchor):
                            if key>=anchor-128:oracle.add(key)
                assert expected==oracle
                assert expected<=candidates,(lengths,graph_rows,rejects,expected-candidates)
                visible_count+=len(expected);vectors+=1
    negatives=0
    bad=[([1,2],1,2,0),([0,0,4100],2,4100,5),([0,4101],1,4100,5),([0,4100],1,4100,4100),([0,5],1,5,0),([0.0,4100.0],1,4100,5)]
    for b,n,t,g in bad:
        try:plan_overflow(b,num_reqs=n,num_tokens=t,graph_prefix=g)
        except ValueError:negatives+=1
        else:raise AssertionError(('accepted bad',b,n,t,g))
    native=extract_native(torch);cases=[]
    for lengths in ([4100],[5,4100,5],[4100,4100,5,5],[129,256,4100,1]):
      bounds=[0]
      for x in lengths:bounds.append(bounds[-1]+x)
      n=bounds[-1]; reqs=len(lengths);graph_rows=reqs*5
      p=plan_overflow(bounds,num_reqs=reqs,num_tokens=n,graph_prefix=graph_rows)
      for rep in range(6):
        rejects=[rng.randint(0,min(4,x-1)) for x in lengths]
        aux=[torch.randn(n,8) for _ in range(3)];last=torch.randn(n,6)
        positions=torch.arange(n,dtype=torch.int64)+113
        slots=torch.stack([torch.arange(n,dtype=torch.int64)+1,torch.arange(n,dtype=torch.int64)+n+2])
        # Evicted context blocks and rejected rows never write native cache.
        for start,end,r in zip(bounds,bounds[1:],rejects):
            slots[:,start:max(start,end-r-256)]=-1
            if r:slots[:,end-r:end]=-1
        source=[h.clone() for h in aux]+[positions.clone(),slots.clone()]
        reject_tensor=torch.tensor(rejects,dtype=torch.int32)
        def make():
            obj=S(hidden_states=torch.full((8576,6),float('nan')),_aux_staging=torch.full((160,24),float('nan')),
                _num_rejected=torch.full((32,),-17,dtype=torch.int32),_context_slot_mappings=slots.clone(),
                context_positions=positions.clone(),_layer_group_idx=[0,1,0],num_speculative_steps=4,max_num_tokens=8576,
                target_input_buffers=S(query_start_loc=torch.tensor(bounds)),supports_decode_metadata_update=False)
            cache={}
            def combine(x):return x[:,:6]+x[:,8:14]*2+x[:,16:22]*3
            def insert(h,pos,mappings):
                for layer,ss in enumerate(mappings):
                    for j,slot in enumerate(ss.tolist()):
                        if slot>=0:cache[(layer,slot)]=(int(pos[j]),h[j].clone())
            obj.model=S(combine_hidden_states=combine,precompute_and_store_context_kv=insert)
            obj.prepare_context_anchor=lambda *args:None
            for name in ['_store_hidden_states','_precompute_context_kv','_num_graph_context_tokens']:
                setattr(obj,name,native[name].__get__(obj))
            return obj,cache
        ref,refcache=make();cand,candcache=make()
        batch=S(num_reqs=reqs,num_tokens=n)
        native['_prepare_graph_replay'](ref,batch,reqs,last,aux,reject_tensor,False)
        runtime.execute_plan(cand,batch,last,aux,reject_tensor,p,torch,None,record_stream=False)
        # Captured FULL prefix executes after eager overflow, in native order.
        native['_prepare_graph_forward'](ref,reqs,None)
        native['_prepare_graph_forward'](cand,reqs,None)
        assert torch.equal(ref._aux_staging[:graph_rows],cand._aux_staging[:graph_rows])
        assert torch.equal(ref._num_rejected,cand._num_rejected)
        required=visible_context_indices(bounds,rejects);compared=0
        for layer,gid in enumerate(ref._layer_group_idx):
            for row in required:
                slot=int(slots[gid,row])
                if slot<0:continue
                a1,h1=refcache[(layer,slot)];a2,h2=candcache[(layer,slot)]
                assert a1==a2 and torch.equal(h1,h2)
                compared+=1
        for h,x in zip(aux+[positions,slots],source):assert torch.equal(h,x)
        assert torch.isnan(cand.hidden_states[graph_rows:n]).all()
        cases.append(dict(lengths=lengths,rejected=rejects,graph_rows=graph_rows,original_overflow=n-graph_rows,compact_overflow=len(p.indices),compared_visible_slots=compared))
    # Exercise exact runtime guard with metadata-only fake CUDA tensors. Any
    # tensor host sync/data access would raise here; no CUDA is initialized.
    device=S(type='cuda')
    class MetaTensor:
        def __init__(self,shape,dtype):self.shape=shape;self.ndim=len(shape);self.dtype=dtype;self.device=device
        def is_contiguous(self):return True
        def item(self):raise AssertionError('forbidden GPU scalar read')
        def cpu(self):raise AssertionError('forbidden GPU host transfer')
    ft=S(Tensor=MetaTensor,bfloat16='bf16',int64='i64',int32='i32',
         compiler=S(is_compiling=lambda:False),cuda=S(is_current_stream_capturing=lambda:False))
    cfg=S(model_type='deepseek_v4',sliding_window=128,hidden_size=4096,head_dim=512,
          num_attention_heads=64,dspark_target_layer_ids=[40,41,42])
    model=type('DSparkDeepseekV4ForCausalLM',(),{})()
    model.model=S(layers=[S(attn=S(compress_ratio=1,window_size=128)) for _ in range(3)])
    obj=S(_speculator_name='DSpark',draft_model_config=S(hf_config=cfg),num_speculative_steps=4,
          num_query_per_req=4,enable_adaptive_verification=False,context_kv_only=False,dcp_size=1,
          _aux_staging=MetaTensor((160,12288),'bf16'),max_num_tokens=8576,model=model,
          hidden_states=MetaTensor((8576,4096),'bf16'),context_positions=MetaTensor((8576,),'i64'),
          _context_slot_mappings=MetaTensor((2,8576),'i64'),_layer_group_idx=[0,1,0],
          _num_graph_context_tokens=lambda r:r*5)
    mb=S(num_reqs=2,num_tokens=4105,query_start_loc_np=np.array([0,4100,4105],dtype=np.int32),
         num_scheduled_tokens=np.array([4100,5],dtype=np.int32),cu_num_logits_np=np.array([0,1,6],dtype=np.int32),
         num_draft_tokens_per_req=np.array([0,4],dtype=np.int32),pcp=None,num_admitted_draft_tokens=None)
    ma=[MetaTensor((4105,4096),'bf16') for _ in range(3)];mr=MetaTensor((2,),'i32')
    guard_plan=runtime._shape_guard(obj,mb,2,None,ma,mr,False,ft)
    assert guard_plan.saved_rows==3958
    guard_positives=1
    original_starts=mb.query_start_loc_np
    # Real GPUModelRunner CPU metadata has num_reqs_padded + 1 endpoints.
    for padding in (1,2,6,30):
        mb.query_start_loc_np=np.concatenate([original_starts,np.full(padding,mb.num_tokens,dtype=np.int32)])
        padded_plan=runtime._shape_guard(obj,mb,32,None,ma,mr,False,ft)
        assert padded_plan.boundaries==tuple(original_starts)
        assert padded_plan.graph_prefix==160
        guard_positives+=1
    mb.query_start_loc_np=original_starts
    guard_negatives=0
    for owner,attr,badvalue in [(obj,'enable_adaptive_verification',True),(obj,'dcp_size',2),
         (mb,'query_start_loc_np',np.array([0,4100],dtype=np.int32)),
         (mb,'query_start_loc_np',np.array([0,4100,4105,4104],dtype=np.int32)),
         (mb,'query_start_loc_np',np.array([0,4100,4105,4106],dtype=np.int32)),
         (mb,'query_start_loc_np',np.array([1,4101,4106,4105],dtype=np.int32)),
         (mb,'query_start_loc_np',np.array([0.,4100.,4105.,4105.],dtype=np.float64)),
         (cfg,'sliding_window',256),(cfg,'model_type','deepseek_v41'),
         (mb,'num_scheduled_tokens',np.array([4099,6],dtype=np.int32)),
         (mb,'cu_num_logits_np',np.array([0,1,7],dtype=np.int32)),
         (mb,'num_draft_tokens_per_req',np.array([0,5],dtype=np.int32)),
         (mb,'pcp',S()),(obj,'_layer_group_idx',[0,2,0])]:
        old=getattr(owner,attr);setattr(owner,attr,badvalue)
        try:runtime._shape_guard(obj,mb,2,None,ma,mr,False,ft)
        except (ValueError,AttributeError,TypeError,IndexError):guard_negatives+=1
        else:raise AssertionError(('guard accepted',attr,badvalue))
        finally:setattr(owner,attr,old)
    # Wrapper native fallback must happen before modifying any target state.
    called=[]
    def fallback(*args):called.append(args);return 'native'
    fake_torch=S(compiler=S(is_compiling=lambda:False),cuda=S(is_current_stream_capturing=lambda:False))
    wrapper=runtime.make_wrapper(fallback,torch_module=fake_torch)
    assert wrapper(S(),S(),1,None,None,None,False)=='native' and len(called)==1
    assert not torch.cuda.is_initialized()
    evidence=dict(passed=True,cuda_initialized=False,source_pins=pins,visibility_plans=dimensions,visibility_vectors=vectors,visible_keys_checked=visible_count,
        negative_policy_cases=negatives,native_controlflow_cases=cases,native_fallback_cases=1,metadata_guard_positive=guard_positives,metadata_guard_negatives=guard_negatives,
        scope='CPU indexing/native prefix control-flow only; GEMM/GPU/KV quantization/model quality NOT established',
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in P.iterdir() if p.is_file()})
    with a.output.open('x') as f:json.dump(evidence,f,indent=2)
    print(json.dumps({k:v for k,v in evidence.items() if k not in ['native_controlflow_cases','files','source_pins']},indent=2))

if __name__=='__main__':main()
