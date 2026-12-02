#!/usr/bin/env python3
"""Four-rank native ragged-RS/cooperative frontend admission gate.

Default is inert. Explicit CPU-derived counts file required; never guesses
actual mixed per-rank counts from annotation totals. No service or model.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,os,statistics,traceback
from pathlib import Path

HERE=Path(__file__).resolve().parent
RESULTS=Path('/home/zoujiarui/aiinfra/task4/results')
SITE=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages')
PINS={'vllm/distributed/device_communicators/pynccl.py':'2e63b5e2f08e52d495323ee96b624cce0f94362c175bf3cb0f33efde01b65991',
 'vllm/distributed/device_communicators/pynccl_wrapper.py':'3caa616958b89744620b2309212e4f2c270ada68cb29ab1f148cfce89e294e22',
 'b12x/moe/fused_moe/_impl.py':'fdd204b790df0e237f52f1c2a754cc4e0433b701a7aacc20d8a0896c34a7b49e',
 'b12x/moe/_shared/kernels/dynamic.py':'335bce6271c66989a08ea3a00b023e5a07a6746a459e4bd715c4a068f5ac638a',
 'b12x/moe/_shared/kernels/silu.py':'6fb88796c013a44fb660ea5cb41a4e086e7ca6a3dabaecfd804afeb698a5fe86'}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def exact(a,b):return bool(T.equal(a.view(T.uint8),b.view(T.uint8)))


def validate_counts(value):
    if set(value)!={'counts_a','counts_b','evidence'}:raise ValueError('Exact counts_a/counts_b/evidence schema')
    for key in('counts_a','counts_b'):
        x=value[key]
        if not isinstance(x,list)or len(x)!=4 or any(type(n)is not int or n<0 or n>8576 for n in x)or sum(x)<513 or sum(x)>34304:raise ValueError('Four bounded nonnegative actual rows, large materialized regime')
    evidence=value['evidence']
    if not isinstance(evidence,dict)or not evidence.get('path')or len(evidence.get('sha256',''))!=64 or evidence.get('actual_observed')is not True:raise ValueError('Actual per-rank count evidence path/SHA required, no trace-total inference')
    p=Path(evidence['path'])
    if not p.is_absolute()or not p.is_file()or sha(p)!=evidence['sha256']:raise ValueError('Counts observation evidence changed')
    return value


def validate_environment(environ):
    # Explicit standalone gate. Reject inherited tuning instead of silently
    # clearing it, so a service recipe cannot be mistaken for native188.
    allowed_b12x={'B12X_COMPILE_CACHE_DIR'}
    inherited=sorted(k for k in environ if k.startswith('B12X_')and k not in allowed_b12x)
    if inherited:raise RuntimeError('Inherited B12X controls forbidden: '+','.join(inherited))
    if environ.get('NCCL_PROTO')!='Simple'or environ.get('NCCL_MIN_NCHANNELS')!='16'or environ.get('NCCL_MAX_NCHANNELS')!='16':raise RuntimeError('Exact Simple/16-channel admission recipe required')


def trace_spans(events):
    """Normalize complete events and properly nested Chrome B/E spans."""
    spans=[];stacks={}
    for event in events:
        phase=event.get('ph')
        if phase=='X':spans.append(event)
        elif phase=='B':stacks.setdefault((event.get('pid'),event.get('tid')),[]).append(event)
        elif phase=='E':
            stack=stacks.get((event.get('pid'),event.get('tid')),[])
            if not stack:continue
            begin=stack.pop()
            if event.get('name')not in(None,'',begin.get('name')):raise RuntimeError('Mismatched Chrome begin/end name')
            if event['ts']<begin['ts']:raise RuntimeError('Negative Chrome begin/end duration')
            spans.append(dict(begin,ph='X',dur=event['ts']-begin['ts'],original_phase='B/E'))
    if any(e.get('cat')=='user_annotation'and e.get('name','').startswith('admission-')for stack in stacks.values()for e in stack):raise RuntimeError('Unclosed CPU admission annotation')
    return spans


def trace_overlap(path,expected_frontend_grid=None):
    events=json.loads(Path(path).read_text())['traceEvents']
    spans=trace_spans(events)
    # PyTorch emits a CPU submission annotation AND a same-named GPU span.
    # Only the CPU annotation may define host launch ownership.
    b=[e for e in spans if e.get('cat')=='user_annotation'and e.get('name')=='admission-B-experts']
    if len(b)!=1:raise RuntimeError('One B CPU submission annotation required')
    b=b[0];launches={}
    for e in spans:
        if(e.get('cat')in('cuda_runtime','cuda_driver')and'Launch'in e.get('name','')
           and(e.get('pid'),e.get('tid'))==(b.get('pid'),b.get('tid'))
           and b['ts']<=e['ts']<b['ts']+b['dur']):
            correlation=e.get('args',{}).get('correlation')
            if correlation is not None:
                if correlation in launches:raise RuntimeError('Ambiguous B launch correlation')
                launches[correlation]=e
    kernels=[e for e in spans if e.get('cat')=='kernel']
    frontend=[e for e in kernels if any(s in e.get('name','')for s in('MoEDynamicKernelSilu','MoEDynamicKernelBackend','FrontendCap160Silu'))]
    front=[e for e in frontend if e.get('args',{}).get('correlation')in launches]
    reductions=[e for e in kernels if 'ncclDevKernel_Reduce_Sum'in e.get('name','')]
    if len(front)!=1 or not reductions:raise RuntimeError('Need actual B frontend and native Reduce kernel correlation, no event-only overlap claim')
    bf=front[0]
    phases={}
    for label,marker in(('fc1','W4A8MaterializedPhase1Kernel'),('fc2','W4A8MaterializedPhase2Kernel')):
        found=[e for e in kernels if marker in e.get('name','')and e.get('args',{}).get('correlation')in launches]
        phases[label]=found
    if expected_frontend_grid is not None:
        if bf.get('args',{}).get('grid')!=[1,1,expected_frontend_grid]:raise RuntimeError('Actual B frontend grid does not match named variant')
        for label,found in phases.items():
            if len(found)!=1 or found[0].get('args',{}).get('grid')!=[1,1,376]:raise RuntimeError('Actual '+label+' materialized grid must remain376')
    start=min(e['ts']for e in reductions);end=max(e['ts']+e['dur']for e in reductions)
    # Sum disjoint actual Reduce intervals rather than credit idle gaps in
    # the envelope as observed overlap. NCCL may emit one grouped kernel.
    intervals=sorted((e['ts'],e['ts']+e['dur'])for e in reductions);merged=[]
    for left,right in intervals:
        if merged and left<=merged[-1][1]:merged[-1]=(merged[-1][0],max(merged[-1][1],right))
        else:merged.append((left,right))
    overlap=sum(max(0,min(bf['ts']+bf['dur'],right)-max(bf['ts'],left))for left,right in merged)
    return dict(B_frontend_start=bf['ts'],B_frontend_end=bf['ts']+bf['dur'],
        A_reduce_start=start,A_reduce_end=end,B_frontend_starts_before_A_reduce_end=bf['ts']<end,
        actual_frontend_reduce_overlap_us=overlap,frontend_grid=bf.get('args',{}).get('grid'),
        CPU_annotation=dict(category=b['cat'],pid=b.get('pid'),tid=b.get('tid'),phase=b.get('original_phase','X')),
        B_frontend_host_launch_correlation=bf['args']['correlation'],
        B_frontend_host_launch=dict(name=launches[bf['args']['correlation']]['name'],ts=launches[bf['args']['correlation']]['ts']),
        actual_reduce_intervals=merged,kernel_count=len(kernels),
        materialized_phase_grids={k:[e.get('args',{}).get('grid')for e in v]for k,v in phases.items()},trace=str(path))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--counts',type=Path);p.add_argument('--results',type=Path);p.add_argument('--rounds',type=int,default=7);a=p.parse_args()
    if not a.run:
        print(json.dumps(dict(run=False,CUDA_imported=False,physical_gpus=[0,1,2,3],requires='actual counts_a/counts_b+evidence JSON, four torchrun workers',
            variants=['serial188','overlap188','overlap160'],synthetic_values=True,native_ragged_RS=True,full_AgRs_dispatch_replay=False)));return 0
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3'or int(os.environ.get('WORLD_SIZE','0'))!=4:raise RuntimeError('Root four-worker physical0123 only')
    if os.environ.get('TASK4_RUNTIME')not in(None,'0')or any(k.startswith('TASK3_')for k in os.environ):raise RuntimeError('Clean standalone process required')
    if a.counts is None or a.results is None or not a.results.resolve().is_relative_to(RESULTS)or not 3<=a.rounds<=12:raise ValueError('Explicit counts/new own result, bounded rounds')
    validate_environment(os.environ)
    counts=validate_counts(json.loads(a.counts.read_text()))
    manifest=json.loads((HERE/'manifest.json').read_text())
    for name,want in manifest['files'].items():
        if sha(HERE/name)!=want:raise RuntimeError('Gate source drift '+name)
    for name,want in PINS.items():
        if sha(SITE/name)!=want:raise RuntimeError('Actual native ABI source drift '+name)
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK'])
    if rank!=local or rank not in range(4):raise RuntimeError('Exact one-node rank mapping required')
    # Root prepares directory before torchrun; avoids rank-creation races.
    plan=a.results/'admission-plan.json'
    if not plan.is_file():raise ValueError('Run prepare.py before four-worker gate')
    planned=json.loads(plan.read_text())
    if planned.get('counts_sha256')!=sha(a.counts)or planned.get('package_manifest_sha256')!=sha(HERE/'manifest.json'):raise RuntimeError('Prepared gate/counts source lock differs')
    if any((a.results/f'rank{i}').exists()for i in range(4)):raise RuntimeError('Fresh rank output directories required')
    # Control synchronization precedes per-rank directory creation below.
    import torch,torch.distributed as dist
    import datetime
    global T
    T=torch;torch.cuda.set_device(local)
    dist.init_process_group('gloo',timeout=datetime.timedelta(seconds=600))
    dist.barrier()
    out=a.results/f'rank{rank}';out.mkdir(exist_ok=False)
    for key,sub in [('TMPDIR','tmp'),('B12X_COMPILE_CACHE_DIR','b12x'),('CUTE_DSL_CACHE_DIR','cute'),('CUTE_DSL_DUMP_DIR','artifacts'),('CUDA_CACHE_PATH','cuda'),('TRITON_CACHE_DIR','triton')]:
        dest=out/'cache'/sub;dest.mkdir(parents=True);os.environ[key]=str(dest)
    record=dict(rank=rank,status='initializing',passed=False,counts=counts,native_pins=PINS,
        formal_eligible=False,synthetic_operator_values=True,full_dispatch_replay=False,environment={k:v for k,v in os.environ.items()if k.startswith(('B12X_','NCCL_'))},variants={})
    def save(): (out/'summary.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    save()
    try:
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
        comm=PyNcclCommunicator(dist.group.WORLD,device=torch.device('cuda',local))
        if not comm.available or comm.disabled:raise RuntimeError('Actual native PyNCCL communicator required')
        from b12x.moe import fused_moe
        from b12x.moe.fused_moe._tuning import MoeDecodeConfig
        import factory
        record['factory']=factory.install()
        props=torch.cuda.get_device_properties(local)
        if(props.major,props.minor)!=(12,0)or props.multi_processor_count!=188:raise RuntimeError('Exact SM120/188SM hypothesis only')
        E,H,I,K=64,4096,2048,6
        gen=torch.Generator(device='cuda').manual_seed(17031+rank)
        w1=torch.randint(0,256,(E,2*I,H//2),device='cuda',dtype=torch.uint8,generator=gen)
        w2=torch.randint(0,256,(E,H,I//2),device='cuda',dtype=torch.uint8,generator=gen)
        for w in(w1,w2):
            mag=w&0x77;nz=(mag|mag>>1|mag>>2)&0x11;w.bitwise_and_(0x77|(nz<<3))
        weight_plan=fused_moe.plan_weights(quant_modes='w4a8_mx',source_format='fp4_e8m0_k32',activation='silu',params_dtype=torch.bfloat16,num_experts=E,hidden_size=H,intermediate_size=I,w13_layout='w31')
        ones=torch.ones(E,device='cuda')
        prepared=fused_moe.prepare_weights(plan=weight_plan,w1_fp4=w1,w2_fp4=w2,
            w1_blockscale=torch.full((E,2*I,H//32),120,device='cuda',dtype=torch.uint8),
            w2_blockscale=torch.full((E,H,I//32),120,device='cuda',dtype=torch.uint8),
            w1_global_scale=ones,w2_global_scale=ones,a1_gscale=ones,a2_gscale=ones,params_dtype=torch.bfloat16)
        del w1,w2
        contexts=[]
        for lane,key in enumerate(('counts_a','counts_b')):
            n=sum(counts[key]);g=torch.Generator(device='cuda').manual_seed(73119+lane)
            x=torch.randn(n,H,device='cuda',dtype=torch.bfloat16,generator=g)*.25
            globalids=torch.rand(n,256,device='cuda',generator=g).topk(K,dim=-1).indices.int()
            owned=(globalids>=rank*E)&(globalids<(rank+1)*E)
            ids=torch.where(owned,globalids-rank*E,-1).contiguous()
            weights=torch.rand(n,K,device='cuda',generator=g);weights/=weights.sum(-1,keepdim=True);weights=torch.where(owned,weights,0).contiguous()
            config=MoeDecodeConfig(backend='dynamic',route_planner='internal',max_active_clusters=None,dynamic_tile_m=128,dynamic_route_mode='grouped')
            plan=fused_moe.plan(fused_moe.Caps(max_tokens=n,num_topk=K,device=x.device,weight_plan=prepared.plan,core_token_counts=(n,),route_num_experts=0,quant_mode='w4a8_mx',frozen=True,deterministic_output=True,decode_config=config))
            specs=plan.scratch_specs();scratch=torch.empty(specs[0].shape,device='cuda',dtype=torch.uint8)
            owner=torch.full((n*H+512,),7.,device='cuda',dtype=torch.bfloat16);output=owner[256:-256].reshape(n,H)
            binding=fused_moe.bind(plan,scratch=scratch,a=x,experts=prepared,topk_weights=weights,topk_ids=ids,output=output,input_scales_static=True)
            contexts.append(dict(binding=binding,output=output,owner=owner,scratch=scratch,inputs=(x,ids,weights)))
        ca,cb=contexts;A,B,communication=[torch.cuda.Stream()for _ in range(3)]
        received=torch.empty((counts['counts_a'][rank],H),device='cuda',dtype=torch.bfloat16)
        received_oracle=None
        def op(ctx,arm):
            with factory.use(arm):fused_moe.run(binding=ctx['binding'])
        for ctx in contexts:op(ctx,'native188')
        torch.cuda.synchronize();oracle=[ctx['output'].clone()for ctx in contexts]
        for ctx in contexts:op(ctx,'cap160')
        torch.cuda.synchronize()
        for lane,(ctx,ref)in enumerate(zip(contexts,oracle)):
            if not bool(torch.isfinite(ref).all())or not exact(ctx['output'],ref):
                torch.save(dict(lane=lane,actual=ctx['output'].cpu(),reference=ref.cpu()),out/'initial-equivalence-failure.pt')
                raise RuntimeError('Initial finite same-pack cap/native byte equivalence failed')
        record['factory_calls_after_warmup']=list(factory.CALLS)
        def cycle(variant,profile=False):
            nonlocal received_oracle
            arm='cap160'if variant=='overlap160'else'native188'
            for ctx in contexts:ctx['owner'].fill_(7.);ctx['output'].fill_(float('nan'))
            base=torch.cuda.Event(enable_timing=True);adone=torch.cuda.Event(enable_timing=True);rsstart=torch.cuda.Event(enable_timing=True);rsdone=torch.cuda.Event(enable_timing=True);bstart=torch.cuda.Event(enable_timing=True);bdone=torch.cuda.Event(enable_timing=True);finish=torch.cuda.Event(enable_timing=True)
            dist.barrier();base.record();A.wait_event(base);B.wait_event(base)
            with torch.cuda.stream(A):
                with torch.profiler.record_function('admission-A-experts'):op(ca,arm)
                adone.record()
            communication.wait_event(adone)
            with torch.cuda.stream(communication):
                rsstart.record()
                comm.reduce_scatterv(received,ca['output'],counts['counts_a'],stream=communication)
                rsdone.record()
            B.wait_event(rsdone if variant=='serial188'else adone)
            with torch.cuda.stream(B):
                bstart.record()
                with torch.profiler.record_function('admission-B-experts'):op(cb,arm)
                bdone.record()
            torch.cuda.current_stream().wait_event(rsdone);torch.cuda.current_stream().wait_event(bdone);finish.record();finish.synchronize()
            for ctx,ref in zip(contexts,oracle):
                if not exact(ctx['output'],ref):
                    torch.save(dict(actual=ctx['output'].cpu(),reference=ref.cpu()),out/(variant+'-numeric-failure.pt'))
                    raise RuntimeError('Cap/full same-pack deterministic output mismatch')
                if not bool((ctx['owner'][:256]==7).all()and(ctx['owner'][-256:]==7).all()):raise RuntimeError('Output guard corrupted')
            if received_oracle is None:received_oracle=received.clone()
            elif not exact(received,received_oracle):
                torch.save(dict(actual=received.cpu(),reference=received_oracle.cpu()),out/(variant+'-RS-failure.pt'))
                raise RuntimeError('Native ragged-RS output changed')
            return dict(cycle_ms=base.elapsed_time(finish),A_experts_ms=base.elapsed_time(adone),
                RS_start_ms=base.elapsed_time(rsstart),RS_end_ms=base.elapsed_time(rsdone),
                B_event_start_ms=base.elapsed_time(bstart),B_end_ms=base.elapsed_time(bdone),
                event_brackets_only=True,output_byte_exact=True,guards=True)
        variants=('serial188','overlap188','overlap160')
        for variant in variants:cycle(variant)
        sampled={variant:[]for variant in variants}
        for repetition in range(a.rounds):
            for variant in(variants if repetition%2==0 else tuple(reversed(variants))):
                sample=cycle(variant);sampled[variant].append(sample)
                with(out/'samples.jsonl').open('a')as raw:raw.write(json.dumps(dict(repetition=repetition,variant=variant,**sample),allow_nan=False)+'\n')
        for variant in variants:
            samples=sampled[variant]
            record['variants'][variant]=dict(samples=samples,median_cycle_ms=statistics.median(x['cycle_ms']for x in samples),alternating_variant_order=True)
        save()
        # Persist every variant's raw profile before any parser validation.
        # A parser-only failure cannot discard the other two raw timelines.
        for variant in variants:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])as prof:cycle(variant,True)
            trace=out/(variant+'.trace.json');prof.export_chrome_trace(str(trace))
            record['variants'][variant]['trace']=dict(path=str(trace),sha256=sha(trace));save()
        parse_failures={}
        for variant in variants:
            try:record['variants'][variant]['timeline']=trace_overlap(out/(variant+'.trace.json'),160 if variant=='overlap160'else 188)
            except Exception:parse_failures[variant]=traceback.format_exc()
            save()
        if parse_failures:
            record['trace_parse_failures']=parse_failures;save();raise RuntimeError('Strict timeline validation failed; all raw variant traces retained')
        serial=record['variants']['serial188']['median_cycle_ms']
        record.update(status='operator_gate_complete',passed=True,
            overlap160_speedup=serial/record['variants']['overlap160']['median_cycle_ms'],
            actual_admission_observed=record['variants']['overlap160']['timeline']['actual_frontend_reduce_overlap_us']>0)
        save();dist.barrier();dist.destroy_process_group()
    except BaseException:
        record.update(status='failed',traceback=traceback.format_exc());save();raise


if __name__=='__main__':main()
