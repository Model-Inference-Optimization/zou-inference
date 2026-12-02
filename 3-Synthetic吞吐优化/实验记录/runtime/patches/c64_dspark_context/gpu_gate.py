"""RPC-only actual-weight/context-cache gate on private tensors.

Importing this file never initializes CUDA. Parent explicitly calls run(worker)
only on an idle owned service. No production cache/staging/hidden tensor writes.
"""
from pathlib import Path
from types import SimpleNamespace as S
import ast, copy, hashlib, json, time, traceback, os, datetime
from .policy import plan_overflow, visible_context_indices
from . import runtime


def _native_methods(torch):
    path=runtime.SOURCE_ROOT/'v1/worker/gpu/spec_decode/dflash/speculator.py'
    tree=ast.parse(path.read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='DFlashSpeculator')
    names={'_prepare_graph_replay','_store_hidden_states','_precompute_context_kv','_prepare_graph_forward','_num_graph_context_tokens'}
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as native_module
    ns=dict(vars(native_module))
    for n in cls.body:
        if isinstance(n,ast.FunctionDef) and n.name in names:
            exec(compile(ast.fix_missing_locations(ast.Module(body=[n],type_ignores=[])),str(path),'exec'),ns)
    assert names<=ns.keys()
    return ns


def _error(torch,a,b):
    x=a.float();y=b.float();d=x-y
    normx=torch.linalg.vector_norm(x);normy=torch.linalg.vector_norm(y)
    return dict(relative_l2=float(torch.linalg.vector_norm(d)/normx.clamp_min(1e-12)),
                cosine=float((x.flatten()@y.flatten())/(normx*normy).clamp_min(1e-12)),
                max_abs=float(d.abs().max()),finite=bool(torch.isfinite(y).all()),
                equal=bool(torch.equal(x,y)))


def packed_v4_rows(torch,cache,slots,block_size):
    """Exact V4 layout: each block [bs*576 payload][bs*8 UE8M0]."""
    blocks=torch.div(slots,block_size,rounding_mode='floor')
    pos=torch.remainder(slots,block_size)
    flat=cache.view(cache.shape[0],-1)
    payload_cols=pos[:,None]*576+torch.arange(576,device=cache.device,dtype=torch.int64)[None,:]
    scale_cols=block_size*576+pos[:,None]*8+torch.arange(8,device=cache.device,dtype=torch.int64)[None,:]
    data=flat[blocks[:,None],payload_cols]
    scales=flat[blocks[:,None],scale_cols]
    return torch.cat([data,scales],dim=1)


def decode_packed_v4_rows(torch,rows):
    """Native V4: 448 E4M3 bytes, 64 BF16 RoPE dims, seven UE8M0 scales."""
    fp8=rows[:,:448].contiguous().view(torch.float8_e4m3fn).float()
    exp=rows[:,576:583].to(torch.int32)-127
    scales=torch.exp2(exp.float()).repeat_interleave(64,dim=1)
    nope=fp8*scales
    rope=rows[:,448:576].contiguous().view(torch.bfloat16).float()
    return torch.cat([nope,rope],dim=1)


def _run(worker, *, generations=2, _progress=None):
    import torch
    import numpy as np
    from vllm.config import set_current_vllm_config
    from vllm.models.deepseek_v4.nvidia.dspark import _insert_context_kv
    from c64_zeroq.dedicated_runtime import status as zeroq_status
    if generations not in (1,2):raise ValueError('Bounded gate generations must be 1 or 2')
    runtime.check_source_pins()
    if runtime.status()['installed']:raise RuntimeError('Context candidate must remain OFF during qualification')
    runner=worker.model_runner;spec=runner.speculator
    if type(spec).__name__!='DSparkSpeculator' or type(spec.model).__name__!='DSparkDeepseekV4ForCausalLM':
        raise RuntimeError('Unexpected speculator')
    cfg=spec.draft_model_config.hf_config
    if (spec.num_speculative_steps!=4 or spec.enable_adaptive_verification or spec.dcp_size!=1
        or cfg.sliding_window!=128 or cfg.hidden_size!=4096 or tuple(cfg.dspark_target_layer_ids)!=(40,41,42)
        or spec._aux_staging is None):raise RuntimeError('Unqualified K4 context configuration')
    if getattr(runner.parallel_config,'tensor_parallel_size',None)!=1:
        raise RuntimeError('TP1 actual projection gate only')
    device=spec.hidden_states.device
    if device.type!='cuda' or spec.hidden_states.dtype!=torch.bfloat16:raise RuntimeError('Expected CUDA BF16')
    if str(__import__('os').environ.get('CUDA_VISIBLE_DEVICES'))!='0,1,2,3':raise RuntimeError('Only physical GPU0-3')
    # Only inspect immutable descriptors/weights of the real draft model. Every
    # write below targets newly allocated private tensors, never cache pointers.
    layers=spec.model.model.layers
    if len(layers)!=3 or any(l.attn.compress_ratio!=1 or l.attn.window_size!=128 for l in layers):
        raise RuntimeError('Expected three SW-only draft layers')
    from .describe import metadata
    descriptors=metadata(worker)
    if _progress is not None:_progress['actual_cache_descriptors']=descriptors
    prototypes=[]
    for layer in layers:
        a=layer.attn;c=a.swa_cache_layer.kv_cache;bs=a.swa_cache_layer.block_size
        if (c.dtype not in (torch.float8_e4m3fn,torch.uint8) or type(bs)!=int or bs<=0
            or c.numel()==0):
            raise RuntimeError('Gate supports initialized FP8 or packed V4 cache with positive block size')
        # Production cache is only a read-only dtype/blocksize descriptor. It
        # may be a padded/noncontiguous logical view. The gate never views or
        # writes its storage: private caches use the native documented layout.
        if c.dtype==torch.float8_e4m3fn and not all(hasattr(a,k) for k in ['_flashinfer_fp8_kv_scale','_flashinfer_fp8_q_scale_inv']):
            raise RuntimeError('Actual FP8 cache scales absent')
        prototypes.append((a,bs))
    native=_native_methods(torch)
    stream=torch.cuda.current_stream(device)
    start_time=time.monotonic();records=[];active_gate_calls=0
    if _progress is not None:_progress['cases']=records
    oldstatus=runtime.status();src=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # Do not mutate global RNG. Inputs change across generations on a local gen.
    gen=torch.Generator(device=device);gen.manual_seed(731+int(getattr(runner,'dp_rank',0)))
    with torch.inference_mode(),set_current_vllm_config(runner.vllm_config):
      for lengths in ([5],[128],[132],[256],[4100],[5,4100,5],[4100,4100,5,5]):
        bounds=[0]
        for n in lengths:bounds.append(bounds[-1]+n)
        total=bounds[-1];reqs=len(lengths);prefix=native['_num_graph_context_tokens'](S(num_speculative_steps=4,max_num_tokens=8576),reqs)
        if prefix>total:raise RuntimeError('bad gate fixture')
        try:plan=plan_overflow(bounds,num_reqs=reqs,num_tokens=total,graph_prefix=prefix)
        except ValueError:plan=None
        for rejection in range(5):
          rejected=[min(rejection,n-1) for n in lengths]
          for generation in range(generations):
            aux=[torch.randn((total,4096),dtype=torch.bfloat16,device=device,generator=gen) for _ in range(3)]
            # Preserve target aux immutable. A GPU checksum is only used for this
            # test, never by the installed runtime candidate.
            auxcopies=[x.clone() for x in aux]
            positions_cpu=np.concatenate([np.arange(73+i*37,73+i*37+n,dtype=np.int64) for i,n in enumerate(lengths)])
            positions=torch.tensor(positions_cpu,dtype=torch.int64,device=device)
            slotmaps=[];block_counts=[];cpu_slotmaps=[]
            for a,bs in prototypes:
                nextblock=2;slots=[]
                for i,n in enumerate(lengths):
                    offset=(73+i*37)%bs
                    local=np.arange(offset,offset+n,dtype=np.int64)
                    slots.extend((nextblock*bs+local).tolist());nextblock+=(offset+n+bs-1)//bs+1
                ss=np.asarray(slots,dtype=np.int64)
                for lo,hi,rr in zip(bounds,bounds[1:],rejected):
                    ss[lo:max(lo,hi-rr-256)]=-1
                    if rr:ss[hi-rr:hi]=-1
                cpu_slotmaps.append(ss.copy());slotmaps.append(torch.tensor(ss,device=device,dtype=torch.int64));block_counts.append(nextblock+1)
            # Three layer groups intentionally separate, matching native layer
            # ordering while exercising different block-size/position mappings.
            allslots=torch.stack(slotmaps);positions_copy=positions.clone();allslots_copy=allslots.clone();cache_sets=[];context_capture=[{},{}]
            production_ptrs=[a.swa_cache_layer.kv_cache.data_ptr() for a,_ in prototypes]
            for side in range(2):
                cs=[]
                for (a,bs),nb in zip(prototypes,block_counts):
                    c=torch.empty((nb,bs,584 if a.swa_cache_layer.kv_cache.dtype==torch.uint8 else 512),device=device,dtype=a.swa_cache_layer.kv_cache.dtype)
                    c.view(torch.uint8).fill_(0x5A)
                    assert c.data_ptr() not in production_ptrs
                    cs.append(c)
                cache_sets.append(cs)
            def make_obj(side):
                def precompute(main, pos, groups):
                    context_capture[side]['main']=main.clone()
                    context_capture[side]['positions']=pos.clone()
                    allkv=spec.model.model.context_wkv_proj(main).view(main.shape[0],3,512)
                    for li,((a,bs),kv,slots) in enumerate(zip(prototypes,allkv.unbind(1),groups,strict=True)):
                        norm=a.kv_norm(kv)
                        fake=S(swa_cache_layer=S(kv_cache=cache_sets[side][li],block_size=bs),
                               rotary_emb=a.rotary_emb,n_local_heads=a.n_local_heads,head_dim=a.head_dim,
                               padded_heads=a.padded_heads,eps=a.eps,
                               _flashinfer_fp8_kv_scale=getattr(a,'_flashinfer_fp8_kv_scale',None),
                               _flashinfer_fp8_q_scale_inv=getattr(a,'_flashinfer_fp8_q_scale_inv',None))
                        _insert_context_kv(fake,norm,pos,slots)
                obj=S(hidden_states=torch.full((total,4096),float('nan'),dtype=torch.bfloat16,device=device),
                    _aux_staging=torch.full((prefix,12288),float('nan'),dtype=torch.bfloat16,device=device),
                    _num_rejected=torch.full((reqs,),-17,dtype=torch.int32,device=device),
                    _context_slot_mappings=allslots,context_positions=positions,
                    _layer_group_idx=[0,1,2],num_speculative_steps=4,max_num_tokens=8576,
                    target_input_buffers=S(query_start_loc=torch.tensor(bounds,device=device,dtype=torch.int32)),
                    supports_decode_metadata_update=False,
                    model=S(combine_hidden_states=spec.model.combine_hidden_states,
                            precompute_and_store_context_kv=precompute),prepare_context_anchor=lambda *x:None)
                for name in ['_store_hidden_states','_precompute_context_kv','_num_graph_context_tokens']:
                    setattr(obj,name,native[name].__get__(obj))
                return obj
            ref=make_obj(0);cand=make_obj(1);batch=S(num_reqs=reqs,num_tokens=total)
            rejects=torch.tensor(rejected,dtype=torch.int32,device=device)
            native['_prepare_graph_replay'](ref,batch,reqs,None,aux,rejects,False)
            ref_overflow={k:v.clone() for k,v in context_capture[0].items()}
            if plan is None:
                native['_prepare_graph_replay'](cand,batch,reqs,None,aux,rejects,False)
            else:
                runtime.execute_plan(cand,batch,None,aux,rejects,plan,torch,stream)
                active_gate_calls+=1
            cand_overflow={k:v.clone() for k,v in context_capture[1].items()}
            # These are exact AST-native captured prefix operations, run eagerly
            # here on private buffers. Actual graph replay canary remains a later
            # full-worker request qualification; this gate doesn't claim it.
            native['_prepare_graph_forward'](ref,reqs,None)
            native['_prepare_graph_forward'](cand,reqs,None)
            torch.cuda.synchronize(device)
            if not torch.equal(ref._aux_staging,cand._aux_staging) or not torch.equal(ref._num_rejected,cand._num_rejected):
                raise RuntimeError('Native prefix/rejection state changed')
            if (any(not torch.equal(a,b) for a,b in zip(aux,auxcopies))
                or not torch.equal(positions,positions_copy) or not torch.equal(allslots,allslots_copy)):
                raise RuntimeError('Target aux/positions/slots modified')
            projection={}
            if plan is not None:
                idx=torch.tensor([x-prefix for x in plan.indices],device=device,dtype=torch.int64)
                projection=_error(torch,torch.index_select(ref_overflow['main'],0,idx),cand_overflow['main'])
                if not projection['finite'] or projection['relative_l2']>0.005 or projection['cosine']<0.99998:
                    raise RuntimeError('Actual main projection numerical screen failed: '+json.dumps(projection))
            visible=sorted(visible_context_indices(bounds,rejected));cache_errors=[]
            for li,(ca,cb,ss,bs) in enumerate(zip(cache_sets[0],cache_sets[1],cpu_slotmaps,[p[1] for p in prototypes])):
                touched=[int(ss[i]) for i in visible if ss[i]>=0]
                ti=torch.tensor(touched,device=device,dtype=torch.int64)
                if ca.dtype==torch.uint8:
                    va=packed_v4_rows(torch,ca,ti,bs);vb=packed_v4_rows(torch,cb,ti,bs)
                    decoded_a=decode_packed_v4_rows(torch,va);decoded_b=decode_packed_v4_rows(torch,vb)
                else:
                    va=torch.index_select(ca.view(-1,512),0,ti);vb=torch.index_select(cb.view(-1,512),0,ti)
                    decoded_a=va;decoded_b=vb
                e=_error(torch,decoded_a,decoded_b);e['layer']=li;e['visible_slots']=len(touched)
                e['layout']='V4 packed584' if ca.dtype==torch.uint8 else 'per-tensor FP8'
                # Byte identity is recorded, and small different FP8 bins may be
                # allowed only at screening stage; final draft-ID gate still needed.
                e['byte_equal']=bool(torch.equal(va.view(torch.uint8),vb.view(torch.uint8)))
                if not e['finite'] or e['relative_l2']>0.03 or e['cosine']<0.999:
                    raise RuntimeError('Actual visible FP8 cache numerical screen failed: '+json.dumps(e))
                for c in [ca,cb]:
                    if not bool((c[:2].view(torch.uint8)==0x5A).all()) or not bool((c[-1:].view(torch.uint8)==0x5A).all()):
                        raise RuntimeError('Private null/guard block modified')
                cache_errors.append(e)
            records.append(dict(lengths=lengths,rejected=rejected,generation=generation,
                compact_active=plan is not None,saved_rows=plan.saved_rows if plan else 0,
                projection=projection,cache=cache_errors,prefix_equal=True,target_immutable=True,guards_unchanged=True))
            del aux,auxcopies,ref,cand,cache_sets,allslots,positions,context_capture,ref_overflow,cand_overflow
            del va,vb,decoded_a,decoded_b,positions_copy,allslots_copy
    torch.cuda.synchronize(device)
    if [a.swa_cache_layer.kv_cache.data_ptr() for a,_ in prototypes]!=production_ptrs:
        raise RuntimeError('Production cache descriptor changed')
    result=dict(passed=True,physical_gpus=[0,1,2,3],rank=int(getattr(runner,'dp_rank',0)),
        cases=records,actual_weight_projection=True,actual_rope_quant_cache_insert=True,
        private_cache_only=True,production_cache_mutation=False,compaction_gate_calls=active_gate_calls,
        zeroq_active=zeroq_status(),insert_op_module=_insert_context_kv.__module__,
        actual_layouts=[str(a.swa_cache_layer.kv_cache.dtype) for a,_ in prototypes],
        elapsed_seconds=time.monotonic()-start_time,source_sha256=src,
        runtime_before=oldstatus,runtime_after=runtime.status(),
        actual_query_graph_qualified=False,draft_ids_qualified=False,model_quality_established=False)
    return result



OUTPUT_ROOT=Path(__file__).resolve().parents[3]/'results/context-projection-gate-003'


def run(worker, *, generations=2):
    """Parent-triggered RPC, persist every rank including failures exactly once."""
    import torch
    # Root explicitly invokes this method after the official bench is idle.
    # Caller-owned process maps logical0..3 directly to physical0..3.
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3':
        raise RuntimeError('Context qualification limited to physical GPU0-3')
    rank=worker.model_runner.speculator.hidden_states.device.index
    if rank not in (0,1,2,3):raise RuntimeError('Unexpected current CUDA device')
    OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)
    claim=OUTPUT_ROOT/f'rank{rank}.claim.json'
    target=OUTPUT_ROOT/f'rank{rank}.json'
    if target.exists():raise RuntimeError('Rank qualification evidence already exists; refusing replay')
    with claim.open('x') as f:
        json.dump(dict(physical_gpu=rank,pid=os.getpid(),generations=generations,
                       utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),f,indent=2)
    progress={};result=None
    try:
        from .describe import metadata
        progress['actual_cache_descriptors']=metadata(worker)
        with (OUTPUT_ROOT/f'rank{rank}.descriptor.json').open('x') as f:json.dump(progress['actual_cache_descriptors'],f,indent=2)
        result=_run(worker,generations=generations,_progress=progress)
        result['physical_gpu']=rank
        result['rank_evidence']=str(target)
        return result
    except BaseException as exc:
        result=dict(passed=False,physical_gpu=rank,error_type=type(exc).__name__,
                    error=str(exc),traceback=traceback.format_exc(),partial=progress,
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    rank_evidence=str(target),model_quality_established=False)
        raise
    finally:
        # Exclusive final evidence makes success/failure reviewable even when
        # the HTTP collective RPC exposes only DP rank0's return value.
        with target.open('x') as f:json.dump(result,f,indent=2)

def verify_structure_cpu():
    """Check the private-cache harness without importing torch or CUDA."""
    source=Path(__file__).read_text()
    tree=ast.parse(source)
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_run')
    # No assignment may target the actual cache descriptor. Harness writes are
    # only through fake objects whose cache was freshly allocated in run().
    forbidden=[]
    for n in ast.walk(fn):
        if isinstance(n,(ast.Assign,ast.AnnAssign,ast.AugAssign)):
            targets=n.targets if isinstance(n,ast.Assign) else [n.target]
            for t in targets:
                if isinstance(t,ast.Attribute) and t.attr in ('kv_cache','hidden_states','_aux_staging','_num_rejected'):
                    forbidden.append(ast.unparse(t))
    assert not forbidden,forbidden
    assert "cache_sets[side][li]" in source and "c.data_ptr() not in production_ptrs" in source
    assert "actual_query_graph_qualified=False,draft_ids_qualified=False" in source
    ext=Path(__file__).with_name('extension.py').read_text()
    assert 'install()' not in ext and 'check_source_pins()' in ext
    # Every call exercising the candidate primitive stays within a CPU-proven
    # static suffix plan; list expected shapes and branch coverage explicitly.
    fixtures=[]
    for lengths in ([5],[128],[132],[256],[4100],[5,4100,5],[4100,4100,5,5]):
        b=[0]
        for n in lengths:b.append(b[-1]+n)
        try:p=plan_overflow(b,num_reqs=len(lengths),num_tokens=b[-1],graph_prefix=len(lengths)*5)
        except ValueError:p=None
        fixtures.append(dict(lengths=lengths,active=p is not None,saved=p.saved_rows if p else 0))
    assert sum(x['active'] for x in fixtures)==4
    return dict(passed=True,fixtures=fixtures,production_descriptor_assignments=forbidden,
                torch_imported=False,cuda_initialized=False,
                limitation='static harness checks only; GPU RPC not invoked')
