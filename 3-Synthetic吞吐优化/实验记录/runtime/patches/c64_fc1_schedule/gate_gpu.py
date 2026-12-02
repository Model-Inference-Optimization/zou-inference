"""Single GPU byte-exact phase1 A/B. Does not load models or manage services."""
import argparse,os,sys,json,statistics,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-gpu',action='store_true')
    p.add_argument('--gpu',type=int,required=True,choices=range(0,4))
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--source-m',type=int,nargs='+',default=[64,128],choices=[16,64,128])
    p.add_argument('--variant',required=True,choices=['compact_a', 'paired_compact_a', 'paired_compact_a_cta3'])
    p.add_argument('--experts',type=int,default=64,choices=[8,64])
    p.add_argument('--tile-pattern',choices=['single','ragged'],default='ragged')
    p.add_argument('--swiglu-limit',type=float,default=10.0)
    p.add_argument('--iterations',type=int,default=10)
    p.add_argument('--rounds',type=int,default=7)
    args=p.parse_args()
    if not args.run_gpu or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu):
        raise SystemExit('Require --run-gpu and exactly one matching allowed GPU')
    if args.iterations<1 or args.rounds<3:raise SystemExit('Positive iterations and >=3 rounds required')
    if not args.results.resolve().is_relative_to(ROOT.parents[2]/'results'):raise SystemExit('Results must stay in task4/results')
    if args.results.exists():raise SystemExit('Use a fresh results directory')
    busy=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),
        '--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    if busy:raise SystemExit('GPU busy; no process will be signaled: '+busy)
    args.results.mkdir(parents=True)
    sys.path.insert(0,str(ROOT.parent))
    import hashlib,importlib
    manifest=json.loads((ROOT/'manifest.json').read_text())
    for name,want in manifest['variants'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=want:raise RuntimeError('Candidate source drift')
    if hashlib.sha256(Path(manifest['source']).read_bytes()).hexdigest()!=manifest['source_sha256']:raise RuntimeError('Reference source drift')
    if hashlib.sha256(Path(manifest['helper_source']).read_bytes()).hexdigest()!=manifest['helper_sha256']:raise RuntimeError('Register quant helper drift')
    for name,want in manifest['gate_sources'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=want:raise RuntimeError('Gate source drift: '+name)
    import torch,cutlass,cutlass.cute as cute,cuda.bindings.driver as cuda
    from cutlass.cutlass_dsl import Int32
    from cutlass.base_dsl.compiler import OptLevel
    from b12x._lib.compiler import compile as b12x_compile,KernelCompileSpec
    from b12x._lib.utils import make_ptr,current_cuda_stream
    Candidate=importlib.import_module('c64_fc1_schedule.'+args.variant).W4A8MaterializedPhase1Kernel
    from materialized_fc1_regquant_20261115.phase1_register import W4A8MaterializedPhase1Kernel as Reference
    torch.cuda.set_device(0);torch.manual_seed(151115)
    props=torch.cuda.get_device_properties(0)
    if (props.major,props.minor)!=(12,0):raise SystemExit('SM120 required')
    from c64_fc1_schedule.gate_launch import Launch
    model_config=json.loads((Path('/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731/config.json')).read_text())
    if model_config.get('swiglu_limit') != args.swiglu_limit:raise RuntimeError('Gate must use actual model SwiGLU limit')
    E,H,I=args.experts,4096,2048
    NT=I//128;KT=H//128;WT=2*I//256
    def emit(stage,**kw):
        row={'stage':stage,**kw}
        with (args.results/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    # Synthetic but valid packed FP4 nibble planes. Both kernels consume the
    # identical native repacked layout; comparison tests the entire phase1.
    wb=torch.randint(0,256,(E*WT*KT*4096*4,),dtype=torch.uint8,device='cuda')
    mag=wb&0x77;nz=(mag|mag>>1|mag>>2)&0x11;wb.bitwise_and_(0x77|(nz<<3))
    weights=wb.view(torch.uint32)
    scales=torch.full((E*WT*KT*256,),0x78787878,dtype=torch.uint32,device='cuda')
    alpha=torch.linspace(.75,1.25,E,device='cuda');gscale=torch.full((1,),.875,device='cuda');dummy=torch.zeros(1,device='cuda')
    cases=[];timings=[]
    for source_m in args.source_m:
        # Ragged experts deliberately include 0,1,2,3 published tiles.
        # This exercises non-identity expert_tile_base and persistent task reuse.
        tile_counts=[1]*E if args.tile_pattern=='single' else [0,1,2,3,1,3,2,1]*(E//8)
        base_values=[0]
        for count in tile_counts:base_values.append(base_values[-1]+count)
        source_tiles=base_values[-1]
        tile_experts=[e for e,count in enumerate(tile_counts) for _ in range(count)]
        rows=source_tiles*source_m;inter_words=rows*(I+I//32)//4
        dtypes=[cutlass.Uint8,cutlass.Uint8,cutlass.Uint32,cutlass.Uint32,cutlass.Uint32,
            cutlass.Int32,cutlass.Float32,cutlass.Int32,cutlass.Int32,cutlass.Int32,
            cutlass.Float32,cutlass.Float32,cutlass.Float32]
        def ptr(dtype,t=None):return make_ptr(dtype,16 if t is None else t.data_ptr(),cute.AddressSpace.gmem,assumed_align=16)
        funcs=[]
        for label,Klass in [('reference',Reference),('candidate',Candidate)]:
            kernel=Klass(source_tile_m=source_m,num_topk=6,activation='silu',swiglu_limit=args.swiglu_limit)
            emit('compile',source_m=source_m,variant=label)
            funcs.append(b12x_compile(Launch(kernel,E,source_m,H,I,source_tiles=source_tiles),*[ptr(d) for d in dtypes],
                Int32(props.multi_processor_count),current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key('task4.fc1schedule.'+args.variant+'.'+label,1,
                    (source_m,E,H,I,args.tile_pattern,source_tiles,args.swiglu_limit,manifest['variants'][args.variant+'.py'])),
                dsl_compile_options=OptLevel(2)))
        hidden=torch.randn(rows,H,device='cuda').mul_(.25)
        a=hidden.to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1)
        sf=torch.full((rows*H//32,),127,dtype=torch.uint8,device='cuda')
        tokenmap=torch.randperm(rows,device='cuda',dtype=torch.int32)
        tokenweights=torch.ones(rows,device='cuda')
        experts=torch.tensor(tile_experts,device='cuda',dtype=torch.int32).repeat_interleave(NT)
        valid=torch.full((source_tiles*NT,),source_m,dtype=torch.int32,device='cuda')
        bases=torch.tensor(base_values,device='cuda',dtype=torch.int32)
        owners=[torch.full((inter_words*4+8192,),0xa5,dtype=torch.uint8,device='cuda') for _ in range(2)]
        outs=[o[4096:-4096].view(torch.uint32) for o in owners]
        def call(which):
            tensors=[a,sf,weights,scales,outs[which],tokenmap,tokenweights,experts,valid,bases,alpha,gscale,dummy]
            funcs[which](*[ptr(d,t) for d,t in zip(dtypes,tensors)],props.multi_processor_count,current_cuda_stream())
        def compare(name):
            for o in owners:
                assert bool((o[:4096]==0xa5).all()) and bool((o[-4096:]==0xa5).all()),'guard corruption'
            # Entire scratch exact, including untouched invalid rows.
            equal=bool(torch.equal(outs[0],outs[1]))
            if not equal:
                diff=(outs[0].view(torch.uint8)!=outs[1].view(torch.uint8)).nonzero().flatten()
                emit('byte_mismatch',source_m=source_m,case=name,count=diff.numel(),first=diff[:32].tolist())
            assert equal,(source_m,name)
            row={'source_m':source_m,'source_tiles':source_tiles,'tile_pattern':args.tile_pattern,'case':name,'exact_intermediate_bytes':True,'guards':True}
            cases.append(row);emit('numeric_pass',**row)
        for name in ('full','partial','zero_rows','zero_input','mixed_scale','mixed_bscale','expert_tail','clamp_active'):
            scales.fill_(0x78787878);valid.fill_(source_m);a.copy_(hidden.to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1));sf.fill_(127)
            if name=='partial':
                edges=torch.tensor([1,7,8,15,16,17,31,32,33,63,64,65,127,128],device='cuda',dtype=torch.int32)
                lengths=edges[torch.arange(source_tiles,device='cuda')%edges.numel()].clamp(max=source_m)
                valid.copy_(lengths.repeat_interleave(NT))
            elif name=='zero_rows':valid.zero_()
            elif name=='zero_input':a.zero_()
            elif name=='mixed_scale':sf.copy_(torch.randint(123,132,sf.shape,device='cuda',dtype=torch.uint8))
            elif name=='mixed_bscale':
                sb=torch.randint(118,126,(scales.numel()*4,),device='cuda',dtype=torch.uint8)
                scales.copy_(sb.view(torch.uint32))
                sf.copy_(torch.randint(124,130,sf.shape,device='cuda',dtype=torch.uint8))
            elif name=='expert_tail':
                tail_lengths=[]
                for e,count in enumerate(tile_counts):
                    tail_lengths.extend([source_m]*(max(0,count-1)))
                    if count:tail_lengths.append((e*17+1)%(source_m+1))
                valid.copy_(torch.tensor(tail_lengths,device='cuda',dtype=torch.int32).repeat_interleave(NT))
            if name=='clamp_active':
                # Every FP4 weight is +1 with SFB 2^-7; A=+1, SFA=1.
                # K4096 dot is 32, then alpha*gscale yields >=21 > limit10.
                # Both gate and up therefore enter the actual constexpr clamp.
                saved_weights=weights.clone()
                weights.fill_(0x22222222)
                a.fill_(0x38)
                sf.fill_(127)
            for i in range(2):owners[i].fill_(0xa5);call(i)
            torch.cuda.synchronize();compare(name)
            if name=='clamp_active':weights.copy_(saved_weights)
        scales.fill_(0x78787878);valid.fill_(source_m);sf.fill_(127)
        a.copy_(hidden.to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1))
        graphs=[]
        for i in range(2):
            call(i);torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):call(i)
            graphs.append(g)
        for step in (1,2):
            tokenmap.copy_((tokenmap+17)%rows);a.copy_((hidden*(.5**step)).to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1))
            for o in owners:o.fill_(0xa5)
            for g in graphs:g.replay()
            torch.cuda.synchronize();compare('graph_live_change_'+str(step))
        def measure(g):
            s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            for _ in range(3):g.replay()
            s.record()
            for _ in range(args.iterations):g.replay()
            e.record();e.synchronize();return s.elapsed_time(e)/args.iterations
        samples=[]
        for rnd in range(args.rounds):
            row={}
            for i in ((0,1) if rnd%2==0 else (1,0)):
                row['reference_ms' if i==0 else 'candidate_ms']=measure(graphs[i])
            samples.append(row)
        ref=[x['reference_ms'] for x in samples];cand=[x['candidate_ms'] for x in samples]
        result={'source_m':source_m,'experts':E,'source_tiles':source_tiles,'tile_pattern':args.tile_pattern,'tokens':rows,'samples':samples,
            'reference_median_ms':statistics.median(ref),'candidate_median_ms':statistics.median(cand),
            'speedup':statistics.median(ref)/statistics.median(cand),
            'reference_cv':statistics.stdev(ref)/statistics.mean(ref),
            'candidate_cv':statistics.stdev(cand)/statistics.mean(cand)}
        timings.append(result);emit('timing',**result)
    report={'status':'phase1_GPU_byte_exact_gate_passed','variant':args.variant,'gpu':args.gpu,
        'model':props.name,'swiglu_limit':args.swiglu_limit,'clamp_active_projections_min':21.0,'cases':cases,'timings':timings,'source':manifest,
        'model_or_collective_test':False,'formal_throughput_claim':None}
    (args.results/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    emit('complete',summary=str(args.results/'summary.json'))
if __name__=='__main__':main()
