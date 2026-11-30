"""Single GPU byte-exact phase1 A/B. Does not load models or manage services."""
import argparse,os,sys,json,statistics,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-gpu',action='store_true')
    p.add_argument('--gpu',type=int,required=True,choices=range(4,8))
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--source-m',type=int,nargs='+',default=[16,64,128],choices=[16,64,128])
    p.add_argument('--experts',type=int,default=64,choices=[8,64])
    p.add_argument('--iterations',type=int,default=10)
    p.add_argument('--rounds',type=int,default=7)
    args=p.parse_args()
    if not args.run_gpu or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(args.gpu):
        raise SystemExit('Require --run-gpu and exactly one matching allowed GPU')
    if args.iterations<1 or args.rounds<3:raise SystemExit('Positive iterations and >=3 rounds required')
    if not args.results.resolve().is_relative_to(ROOT.parents[2]):raise SystemExit('Results must stay in task3')
    if args.results.exists():raise SystemExit('Use a fresh results directory')
    busy=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),
        '--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    if busy:raise SystemExit('GPU busy; no process will be signaled: '+busy)
    args.results.mkdir(parents=True)
    sys.path.insert(0,str(ROOT.parent))
    from materialized_fc1_regquant_20261115.integration import verify_sources
    manifest=verify_sources()
    import torch,cutlass,cutlass.cute as cute,cuda.bindings.driver as cuda
    from cutlass.cutlass_dsl import Int32
    from cutlass.base_dsl.compiler import OptLevel
    from b12x._lib.compiler import compile as b12x_compile,KernelCompileSpec
    from b12x._lib.utils import make_ptr,current_cuda_stream
    from materialized_fc1_regquant_20261115.phase1_register import W4A8MaterializedPhase1Kernel as Candidate
    from materialized_fc1_regquant_20261115.reference_phase1 import W4A8MaterializedPhase1Kernel as Reference
    torch.cuda.set_device(0);torch.manual_seed(151115)
    props=torch.cuda.get_device_properties(0)
    if (props.major,props.minor)!=(12,0):raise SystemExit('SM120 required')
    from materialized_fc1_regquant_20261115.gate_launch import Launch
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
    alpha=torch.ones(E,device='cuda');gscale=torch.ones(1,device='cuda');dummy=torch.zeros(1,device='cuda')
    cases=[];timings=[]
    for source_m in args.source_m:
        rows=E*source_m;inter_words=rows*(I+I//32)//4
        dtypes=[cutlass.Uint8,cutlass.Uint8,cutlass.Uint32,cutlass.Uint32,cutlass.Uint32,
            cutlass.Int32,cutlass.Float32,cutlass.Int32,cutlass.Int32,cutlass.Int32,
            cutlass.Float32,cutlass.Float32,cutlass.Float32]
        def ptr(dtype,t=None):return make_ptr(dtype,16 if t is None else t.data_ptr(),cute.AddressSpace.gmem,assumed_align=16)
        funcs=[]
        for label,Klass in [('reference',Reference),('candidate',Candidate)]:
            kernel=Klass(source_tile_m=source_m,num_topk=6,activation='silu')
            emit('compile',source_m=source_m,variant=label)
            funcs.append(b12x_compile(Launch(kernel,E,source_m,H,I),*[ptr(d) for d in dtypes],
                Int32(props.multi_processor_count),current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key('task3.materialized_fc1.regquant.'+label,1,
                    (source_m,E,H,I,manifest['generated_sha256']['phase1_register.py'])),
                dsl_compile_options=OptLevel(2)))
        hidden=torch.randn(rows,H,device='cuda').mul_(.25)
        a=hidden.to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1)
        sf=torch.full((rows*H//32,),127,dtype=torch.uint8,device='cuda')
        tokenmap=torch.randperm(rows,device='cuda',dtype=torch.int32)
        tokenweights=torch.ones(rows,device='cuda')
        experts=torch.arange(E,device='cuda',dtype=torch.int32).repeat_interleave(NT)
        valid=torch.full((E*NT,),source_m,dtype=torch.int32,device='cuda')
        bases=torch.arange(E+1,device='cuda',dtype=torch.int32)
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
            row={'source_m':source_m,'case':name,'exact_intermediate_bytes':True,'guards':True}
            cases.append(row);emit('numeric_pass',**row)
        for name in ('full','partial','zero_rows','zero_input','mixed_scale'):
            valid.fill_(source_m);a.copy_(hidden.to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1));sf.fill_(127)
            if name=='partial':
                edges=torch.tensor([1,7,8,15,16,17,31,32,33,63,64,65,127,128],device='cuda',dtype=torch.int32)
                lengths=edges[torch.arange(E,device='cuda')%edges.numel()].clamp(max=source_m)
                valid.copy_(lengths.repeat_interleave(NT))
            elif name=='zero_rows':valid.zero_()
            elif name=='zero_input':a.zero_()
            elif name=='mixed_scale':sf.copy_(torch.randint(123,132,sf.shape,device='cuda',dtype=torch.uint8))
            for i in range(2):owners[i].fill_(0xa5);call(i)
            torch.cuda.synchronize();compare(name)
        valid.fill_(source_m);sf.fill_(127)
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
        result={'source_m':source_m,'experts':E,'tokens':rows,'samples':samples,
            'reference_median_ms':statistics.median(ref),'candidate_median_ms':statistics.median(cand),
            'speedup':statistics.median(ref)/statistics.median(cand),
            'reference_cv':statistics.stdev(ref)/statistics.mean(ref),
            'candidate_cv':statistics.stdev(cand)/statistics.mean(cand)}
        timings.append(result);emit('timing',**result)
    report={'status':'phase1_GPU_byte_exact_gate_passed','gpu':args.gpu,
        'model':props.name,'cases':cases,'timings':timings,'source':manifest,
        'model_or_collective_test':False,'formal_throughput_claim':None}
    (args.results/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    emit('complete',summary=str(args.results/'summary.json'))
if __name__=='__main__':main()
