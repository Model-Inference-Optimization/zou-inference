"""Explicit one-GPU real-shard NVFP4 vs original MXFP8 MoE prototype.

No serving hooks, transport changes, model edits, or distributed launch.
Only root runs this script on physical GPU0 after review. Activation A1/A2
precision intentionally changes; the probe is not a model accuracy claim.
"""
from pathlib import Path
import argparse,contextlib,datetime,hashlib,json,os,statistics,time,traceback
from scales import Checkpoint,conversion_for,convert_scale_bytes

IMPL_SHA='fdd204b790df0e237f52f1c2a754cc4e0433b701a7aacc20d8a0896c34a7b49e'
H=4096
I=2048


def error(torch,reference,actual):
 x=reference.float();y=actual.float();d=x-y;nx=torch.linalg.vector_norm(x);ny=torch.linalg.vector_norm(y)
 return dict(finite=bool(torch.isfinite(y).all()),relative_l2=float(torch.linalg.vector_norm(d)/nx.clamp_min(1e-20)),
             cosine=float((x.flatten()@y.flatten())/(nx*ny).clamp_min(1e-20)),max_abs=float(d.abs().max()),
             rmse=float(d.square().mean().sqrt()),exact=bool(torch.equal(x,y)))


def load_shard(torch,ckpt,layer,start,count):
    """Read original packed tensors to private host RAM; never persist weights."""
    w13=[];w2=[];s13=[];s2=[];v13=[];v2=[];g13=[];g2=[];inventory=[]
    for eid in range(start,start+count):
        parts={}
        for matrix in ('w1','w2','w3'):
            tensors={}
            for field in ('weight','scale'):
                key=f'layers.{layer}.ffn.experts.{eid}.{matrix}.{field}';raw,spec=ckpt.raw(key)
                if field=='weight' and spec['dtype'] not in ('I8','U8'):raise ValueError('Unexpected payload type')
                if field=='scale' and spec['dtype']!='F8_E8M0':raise ValueError('Unexpected scale type')
                t=torch.frombuffer(bytearray(raw),dtype=torch.uint8).reshape(spec['shape']).clone()
                tensors[field]=t
                inventory.append(dict(key=key,shape=spec['shape'],dtype=spec['dtype'],sha256=hashlib.sha256(raw).hexdigest()))
            parts[matrix]=tensors
        # Use up_gate w13 ordering in both native paths and native Torch oracle.
        # This is only logical concatenation in fresh private RAM, not requant.
        w13.append(torch.cat([parts['w3']['weight'],parts['w1']['weight']],dim=0))
        w2.append(parts['w2']['weight'])
        a=parts['w3']['scale'];b=parts['w1']['scale'];c=parts['w2']['scale']
        sc1=torch.cat([a,b],dim=0);sc2=c
        s13.append(sc1);s2.append(sc2)
        cv1=conversion_for(set(sc1.flatten().tolist()));cv2=conversion_for(set(sc2.flatten().tolist()))
        raw1=convert_scale_bytes(bytes(sc1.flatten().tolist()),cv1)
        raw2=convert_scale_bytes(bytes(sc2.flatten().tolist()),cv2)
        v13.append(torch.frombuffer(bytearray(raw1),dtype=torch.uint8).reshape(2*I,H//16).clone())
        v2.append(torch.frombuffer(bytearray(raw2),dtype=torch.uint8).reshape(H,I//16).clone())
        g13.append(cv1.multiplier);g2.append(cv2.multiplier)
    out={k:torch.stack(v).contiguous() for k,v in [('w13',w13),('w2',w2),('s13',s13),('s2',s2),('v13',v13),('v2',v2)]}
    out['g13']=torch.tensor(g13,dtype=torch.float32);out['g2']=torch.tensor(g2,dtype=torch.float32)
    out['inventory']=inventory
    return out


def cpu_oracles(torch,host,x,ids,weights,limit,ref):
    """Native pure-Torch CPU recipe oracle and dequantized-weight FP32 GEMM.

    Evaluate just the requested diagnostic rows; fullchain GPU time is separate.
    NVFP4 runtime alphas are weight_multiplier / activation_reciprocal(1).
    Both A1/A2 activation reciprocals=1 are explicit probe choices, not claimed
    calibrated serving metadata. Per16 native block quant remains dynamic.
    """
    from b12x._lib.intrinsics import swizzle_block_scale
    # Native invalid routes produce0. CPU reference uses safe eid0 with zero
    # weight so its unguarded single-route helper never indexes negative IDs.
    weights=torch.where(ids>=0,weights,torch.zeros_like(weights));ids=ids.clamp_min(0)
    e=host['w13'].shape[0];ones=torch.ones(e,dtype=torch.float32)
    nv1=swizzle_block_scale(host['v13'].view(torch.float8_e4m3fn))
    nv2=swizzle_block_scale(host['v2'].view(torch.float8_e4m3fn))
    a4=ref.moe_reference_nvfp4(x,host['w13'],nv1,host['g13'],host['w2'],nv2,host['g2'],
          ones,ones,ids,weights,e,H,I,activation='silu',swiglu_limit=limit,quant_scale_math='dynamic_precise')
    a8=ref.moe_reference_w4a8_mx(x,host['w13'],host['s13'],None,ones,host['w2'],host['s2'],None,ones,
          ids,weights,e,H,I,activation='silu',swiglu_limit=limit,w13_layout='w13')
    lut=ref._make_fp4_lut(torch.device('cpu'));bf=torch.zeros((x.shape[0],H),dtype=torch.float32)
    for eid in sorted(set(ids.flatten().tolist())):
        mask=(ids==eid).any(1)
        w=ref._dequant_fp4(host['w13'][eid],2*I,H,lut)*torch.exp2(host['s13'][eid].float()-127).repeat_interleave(32,1)
        down=ref._dequant_fp4(host['w2'][eid],H,I,lut)*torch.exp2(host['s2'][eid].float()-127).repeat_interleave(32,1)
        up=x[mask].float()@w[:I].T;gate=x[mask].float()@w[I:].T
        if limit is not None:gate=gate.clamp(max=limit);up=up.clamp(min=-limit,max=limit)
        intermediate=torch.nn.functional.silu(gate)*up
        y=intermediate@down.T
        route=(weights*(ids==eid)).sum(1)[mask]
        bf[mask]+=y*route[:,None]
    return dict(a4=a4,a8=a8,bf16_source_fp32_accum=bf)


def timing(torch,fn,iterations):
    for _ in range(3):fn()
    torch.cuda.synchronize()
    values=[]
    for _ in range(5):
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):fn()
        end.record();end.synchronize();values.append(start.elapsed_time(end)/iterations)
    return dict(median_ms=statistics.median(values),min_ms=min(values),samples_ms=values,iterations=iterations)


def main(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('Explicit physical GPU0 only')
    if os.environ.get('TASK4_RUNTIME')!='0':raise RuntimeError('Standalone TASK4_RUNTIME=0 required')
    import torch,b12x
    from b12x.moe import fused_moe as api
    from b12x.moe.fused_moe import _impl
    from b12x._lib.intrinsics import swizzle_block_scale
    from b12x.moe._shared.kernels import reference as ref
    pins=json.loads(Path(__file__).with_name('native-source-pins.json').read_text())
    native_root=Path(b12x.__file__).resolve().parent
    for relative,digest in pins.items():
        if hashlib.sha256((native_root/relative).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Pinned native B12X source changed: '+relative)
    if args.experts not in (1,64):raise ValueError('Bounded actual expert0 or one64expert shard only')
    if args.experts==1 and args.routes!='local':raise ValueError('Singleexpert requires --routes local')
    if args.experts==1 and args.topk!=1:raise ValueError('Single-expert diagnostic requires topk1')
    if args.experts==64 and args.topk!=6:raise ValueError('Shard probe requires officialtop6')
    torch.set_num_threads(args.cpu_threads)
    device=torch.device('cuda:0');torch.cuda.set_device(device)
    props=torch.cuda.get_device_properties(device)
    if props.major!=12 or props.minor!=0:raise RuntimeError('Expected actual SM120')
    root=Path(__file__).resolve().parents[3];output=args.output
    output.mkdir(parents=True,exist_ok=False)
    result=dict(passed=False,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
       physical_gpu=0,device=props.name,layer=args.layer,start_expert=args.start_expert,experts=args.experts,
       topk=args.topk,route_namespace=args.routes,source_root=str(args.model),model_weight_files_written=False,
       activation_quantization='A1+A2 native NVFP4 E2M1/group16; activation reciprocals1; uncalibrated bounded fixture',
       weight_conversion='packed payload unchanged; exact scale-only E8M0K32=>E4M3K16 + perexpert multiplier',
       model_accuracy_established=False,formal_benchmark=False,cases=[])
    target=output/'result.json'
    try:
        ckpt=Checkpoint(args.model);scales=ckpt.scales(args.layer,range(args.start_expert,args.start_expert+args.experts))
        result['scale_proof']=scales
        host=load_shard(torch,ckpt,args.layer,args.start_expert,args.experts)
        result['source_inventory']=host['inventory']
        config=json.loads((args.model/'config.json').read_text());limit=config.get('swiglu_limit')
        if limit is not None:limit=float(limit)
        result['swiglu_limit']=limit
        gen=torch.Generator(device=device).manual_seed(731)
        prepared={};raw_nv={};cpu_sha={}
        for key,value in host.items():
            if isinstance(value,torch.Tensor):cpu_sha[key]=hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()
        for mode,source in [('nvfp4','modelopt_nvfp4'),('w4a8_mx','fp4_e8m0_k32')]:
            w1=host['w13'].to(device);w2=host['w2'].to(device)
            if mode=='nvfp4':
                b1=swizzle_block_scale(host['v13'].view(torch.float8_e4m3fn).to(device))
                b2=swizzle_block_scale(host['v2'].view(torch.float8_e4m3fn).to(device))
                g1=host['g13'].to(device);g2=host['g2'].to(device)
                raw_nv={'w1':w1,'w2':w2,'b1':b1,'b2':b2,'g1':g1,'g2':g2}
            else:
                b1=host['s13'].to(device);b2=host['s2'].to(device)
                g1=torch.ones(args.experts,device=device);g2=torch.ones_like(g1)
            ones=torch.ones(args.experts,dtype=torch.float32,device=device)
            plan=api.plan_weights(quant_modes=mode,source_format=source,activation='silu',params_dtype=torch.bfloat16,
                  num_experts=args.experts,hidden_size=H,intermediate_size=I,w13_layout='w13')
            experts=api.prepare_weights(plan=plan,params_dtype=torch.bfloat16,w1_fp4=w1,w2_fp4=w2,
                  w1_blockscale=b1,w2_blockscale=b2,w1_global_scale=g1,w2_global_scale=g2,
                  a1_gscale=ones,a2_gscale=ones.clone(),immutable_input_scales=True)
            prepared[mode]=experts
        # Preparation may repack only the private W4A8 owner; original checkpoint
        # and host RAM remain immutable. NVFP4 borrows original packed payload.
        assert torch.equal(raw_nv['w1'].cpu(),host['w13']) and torch.equal(raw_nv['w2'].cpu(),host['w2'])
        nv_before={k:v.clone() for k,v in raw_nv.items()}
        for m in args.rows:
            x=torch.empty((m,H),device=device,dtype=torch.bfloat16)
            ids=torch.empty((m,args.topk),device=device,dtype=torch.int32)
            weights=torch.empty((m,args.topk),device=device,dtype=torch.float32)
            plans={};bindings={};storage={};outs={};graphs={}
            for mode,experts in prepared.items():
                caps=api.Caps(max_tokens=m,num_topk=args.topk,device=device,weight_plan=experts.plan,
                  core_token_counts=(m,),route_num_experts=0,quant_mode=mode,swiglu_limit=limit,
                  deterministic_output=False,frozen=True)
                plan=api.plan(caps)
                # Keep legal native monolithic tactic. Known-bad M64 NVFP4
                # split remains disabled by native config; never force tile.
                if mode=='nvfp4' and plan.launch_plan.decode_config.nvfp4_materialize_intermediate:
                    if plan.launch_plan.decode_config.dynamic_tile_m!=128:raise RuntimeError('Illegal native split tactic')
                if plan.launch_plan.max_tokens_per_launch<m:raise RuntimeError('Shape requires explicit chunking: '+str(m))
                scratch=torch.empty(plan.scratch_specs()[0].shape,device=device,dtype=torch.uint8)
                guard=torch.full((m+2,H),9.75,device=device,dtype=torch.bfloat16);out=guard[1:m+1]
                binding=api.bind(plan,scratch=scratch,a=x,experts=experts,topk_weights=weights,topk_ids=ids,output=out,
                                 input_scales_static=True,fast_math=False)
                plans[mode]=plan;bindings[mode]=binding;storage[mode]=(scratch,guard);outs[mode]=out
            # Real routes cover all64experts uniformly or highly skewed while
            # every route retains official top6 work; no invalid-route shortcut.
            for distribution in ('uniform','skew'):
                outputs_previous={}
                for generation in range(2):
                    x.copy_(torch.randn(x.shape,device=device,dtype=x.dtype,generator=gen)*(1.0 if generation==0 else 0.7))
                    base=torch.arange(m,device=device,dtype=torch.int32)[:,None]
                    offsets=torch.arange(args.topk,device=device,dtype=torch.int32)[None,:]
                    gids=(base*args.topk+offsets+generation*11)%(256 if args.routes=='ep-quarter' else args.experts) if distribution=='uniform' else offsets.expand(m,-1)
                    if args.routes=='ep-quarter':
                        owned=(gids>=args.start_expert)&(gids<args.start_expert+args.experts)
                        ids.copy_(torch.where(owned,gids-args.start_expert,-1))
                    else:ids.copy_(gids)
                    weights.copy_(torch.full_like(weights,1./args.topk))
                    weights.masked_fill_(ids<0,0)
                    before=[v.clone() for v in (x,ids,weights)]
                    for mode in prepared:
                        api.run(binding=bindings[mode])
                    torch.cuda.synchronize()
                    eager={mode:out.clone() for mode,out in outs.items()}
                    if generation==0 and distribution=='uniform':
                        for mode in prepared:
                            graph=torch.cuda.CUDAGraph()
                            for _ in range(2):api.run(binding=bindings[mode])
                            torch.cuda.synchronize()
                            with torch.cuda.graph(graph):api.run(binding=bindings[mode])
                            graphs[mode]=graph
                    for graph in graphs.values():graph.replay()
                    torch.cuda.synchronize()
                    checks={mode:error(torch,eager[mode],outs[mode]) for mode in prepared}
                    for mode,e in checks.items():
                        if not e['finite'] or e['relative_l2']>0.03 or e['cosine']<0.999:raise RuntimeError('Graph/eager numerical screen failed '+mode+' '+json.dumps(e))
                    if any(not torch.equal(a,b) for a,b in zip((x,ids,weights),before)):raise RuntimeError('Input/route mutation')
                    if any(not bool((g[0]==9.75).all() and (g[-1]==9.75).all()) for _,g in storage.values()):raise RuntimeError('Output guard mutated')
                    if generation and any(torch.equal(eager[mode],outputs_previous[mode]) for mode in prepared):raise RuntimeError('Stale changed-input replay')
                    outputs_previous=eager
                    sample=min(args.oracle_rows,m)
                    selected_rows=torch.arange(sample,device=device)
                    # Sample active rows even when this EP shard owns no route
                    # on the first token of the selected changed generation.
                    active_rows=torch.nonzero((ids>=0).any(1),as_tuple=False).flatten()
                    if active_rows.numel()>=sample:selected_rows=active_rows[:sample]
                    cpu=cpu_oracles(torch,host,x[selected_rows].cpu(),ids[selected_rows].cpu(),weights[selected_rows].cpu(),limit,ref)
                    oracle_errors={mode:error(torch,cpu['a4' if mode=='nvfp4' else 'a8'],eager[mode][selected_rows].cpu()) for mode in prepared}
                    # Same recipe/oracle must pass; new A4 vs FP8/BF16 error is
                    # recorded without declaring production/model accuracy.
                    for mode,e in oracle_errors.items():
                        if not e['finite'] or e['relative_l2']>0.05 or e['cosine']<0.998:raise RuntimeError('Native recipe vs CPU oracle failed '+mode+' '+json.dumps(e))
                    case=dict(rows=m,distribution=distribution,generation=generation,graph_eager=checks,
                         native_vs_cpu_oracle=oracle_errors,
                         nvfp4_vs_w4a8=error(torch,eager['w4a8_mx'],eager['nvfp4']),
                         nvfp4_vs_dequantBF16=error(torch,cpu['bf16_source_fp32_accum'],eager['nvfp4'][selected_rows].cpu()),
                         w4a8_vs_dequantBF16=error(torch,cpu['bf16_source_fp32_accum'],eager['w4a8_mx'][selected_rows].cpu()),
                         sample_reference_rows=sample,input_immutable=True,output_guards=True,
                         precision_accuracy_qualified=False,
                         tactics={mode:dict(implementation=plan.launch_plan.implementation,tile_m=plan.launch_plan.decode_config.dynamic_tile_m,
                            split_materialized=plan.launch_plan.decode_config.nvfp4_materialize_intermediate) for mode,plan in plans.items()})
                    if distribution=='uniform' and generation==1:
                        case['gpu_chain_timing']={mode:timing(torch,graph.replay,args.iterations) for mode,graph in graphs.items()}
                    result['cases'].append(case)
                    (output/'progress.json').write_text(json.dumps(result,indent=2))
            del x,ids,weights,plans,bindings,storage,outs,graphs,eager,outputs_previous
        if any(not torch.equal(raw_nv[k],v) for k,v in nv_before.items()):raise RuntimeError('NVFP4 original private source modified')
        for key,digest in cpu_sha.items():
            if hashlib.sha256(host[key].view(torch.uint8).numpy().tobytes()).hexdigest()!=digest:raise RuntimeError('Host source mutated')
        result.update(passed=True,weight_dequant_preserved=True,private_sources_immutable=True,
                      native_nvfp4_chain_executed=True,actual_sass_inspected=False,
                      nvfp4_codepath='native MmaMXF4NVF4Op m16n8k64; exact B12X source pinned',
                      finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    except BaseException as exc:
        result.update(error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
        raise
    finally:
        with target.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(dict(passed=result['passed'],cases=len(result['cases']),evidence=str(target)),indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model',type=Path,default=Path('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731'))
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--start-expert',type=int,default=0);parser.add_argument('--experts',type=int,default=64)
    parser.add_argument('--routes',choices=['local','ep-quarter'],default='ep-quarter')
    parser.add_argument('--topk',type=int,default=6);parser.add_argument('--rows',type=int,nargs='+',default=[80,160,320,4100])
    parser.add_argument('--iterations',type=int,default=10);parser.add_argument('--oracle-rows',type=int,default=2)
    parser.add_argument('--cpu-threads',type=int,default=8)
    args=parser.parse_args();main(args)
