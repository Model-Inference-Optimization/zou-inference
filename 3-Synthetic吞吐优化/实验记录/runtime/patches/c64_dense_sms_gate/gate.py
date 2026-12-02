"""Small standalone dense FP8/UE8M0 SM-budget screen; CPU inert until --run-gpu."""
from __future__ import annotations
import argparse,ast,contextlib,hashlib,json,os,re,statistics,sys,traceback
from pathlib import Path
from datetime import timedelta
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[3]
SITE=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages')
SMS=(188,94,128,160)
SHAPES=((80,4096,8192),(80,32768,1024),(80,4096,4096),(80,1536,4096),(80,4096,2048),
        (160,4096,8192),(160,32768,1024),(160,4096,4096),(160,1536,4096),(160,4096,2048))
PATTERNS=('normal','zero','skew')


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-gpu',action='store_true');p.add_argument('--cpu-check',action='store_true')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--warmup',type=int,default=5);p.add_argument('--repeat',type=int,default=40)
    p.add_argument('--samples',type=int,default=3)
    return p.parse_args(argv)


def validate(args,env):
    out=args.output_dir
    if not out.is_absolute() or not out.is_relative_to(ROOT/'results') or out==ROOT/'results' or '..' in out.parts:
        raise ValueError('explicit isolated result subdirectory required')
    if args.warmup<0 or args.repeat<1 or args.samples<3:raise ValueError('invalid repeat contract')
    if args.run_gpu and (env.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3' or env.get('WORLD_SIZE')!='4' or env.get('LOCAL_WORLD_SIZE')!='4'):
        raise ValueError('exact four physical GPUs0,1,2,3 only')
    if args.run_gpu and (env.get('TASK4_RUNTIME')=='1' or str(ROOT/'runtime') in env.get('PYTHONPATH','')):
        raise ValueError('clean runtime environment required')
    return out


def pins():
    paths=[SITE/'vllm/third_party/deep_gemm/_C.py',SITE/'vllm/third_party/deep_gemm/_C_extension.abi3.so',
        SITE/'vllm/third_party/deep_gemm/__init__.py',SITE/'vllm/third_party/deep_gemm/utils/math.py',
        SITE/'vllm/utils/deep_gemm.py',SITE/'vllm/model_executor/layers/quantization/utils/fp8_utils.py',
        SITE/'vllm/model_executor/kernels/linear/scaled_mm/deep_gemm.py',
        SITE/'vllm/third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh',
        SITE/'vllm/third_party/deep_gemm/include/deep_gemm/impls/sm120_split_k_reduce.cuh']
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


@contextlib.contextmanager
def sm_scope(dg,count):
    previous=int(dg.get_num_sms())
    try:
        dg.set_num_sms(count)
        if int(dg.get_num_sms())!=count:raise RuntimeError('SM setting not applied')
        yield
    finally:
        dg.set_num_sms(previous)
        if int(dg.get_num_sms())!=previous:raise RuntimeError('global SM setting not restored')


def kernel_witness(cache,n,k,sm):
    result=[]
    for p in cache.rglob('kernel.cu'):
        source=p.read_text()
        match=re.search(r'sm120_fp8_fp4_gemm_1d1d_impl<(.+?)>\s*\)',source,re.S)
        if match is None:continue
        fields=[x.strip() for x in match.group(1).split(',')]
        if len(fields)>16 and fields[1:3]==[str(n),str(k)] and fields[15]==str(sm):
            result.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                'N':n,'K':k,'compiled_sms':sm,'compiled_M':fields[0],'tile_MNK':fields[6:9],
                'split_k':fields[26] if len(fields)>26 else None})
    if not result:raise RuntimeError(f'no compiled SM witness for N={n},K={k},SM={sm}')
    return result


def metric(t,a,b):
    a,b=a.float().reshape(-1),b.float().reshape(-1)
    an,bn=float(a.norm()),float(b.norm());zero=not an and not bn
    rel=float((a-b).norm())/max(bn,1e-12)
    cosine=1.0 if zero else float(t.dot(a,b))/max(an*bn,1e-30)
    finite=bool(t.isfinite(a).all() and t.isfinite(b).all())
    return {'relative_l2':rel,'cosine':cosine,'max_abs':float((a-b).abs().max()),
        'bit_exact':bool(t.equal(a,b)),'strict_allclose':bool(t.allclose(a,b,rtol=.01,atol=.01)),
        'passed':finite and rel<=.03 and cosine>=.999}


def main(argv=None):
    args=parse(argv);out=validate(args,os.environ)
    observed=pins();expected=json.loads(Path(__file__).with_name('source-manifest.json').read_text())['sources']
    if observed!=expected:raise RuntimeError('dependency source drift')
    if args.cpu_check or not args.run_gpu:
        print(json.dumps({'CPU_only':True,'shapes':SHAPES,'sms':SMS,'GPU_qualified':False}));return
    rank,local=int(os.environ['RANK']),int(os.environ['LOCAL_RANK'])
    if rank not in range(4) or local not in range(4):raise ValueError('rank mapping outside authorized set')
    cache=out/'cache'/f'rank{rank}'
    dg_cache=out/'cache/deep_gemm'
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',DG_JIT_CACHE_DIR=str(dg_cache),
        FLASHINFER_WORKSPACE_BASE=str(cache/'flashinfer'),XDG_CACHE_HOME=str(cache/'xdg'),TRITON_CACHE_DIR=str(cache/'triton'),
        TORCH_EXTENSIONS_DIR=str(cache/'torch_extensions'),CUDA_CACHE_PATH=str(cache/'cuda'),VLLM_CACHE_ROOT=str(cache/'vllm'),
        VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',DG_PRINT_CONFIGS='1')
    import torch as t
    import torch.distributed as dist
    t.set_num_threads(2);t.set_num_interop_threads(1)
    dist.init_process_group('gloo',timeout=timedelta(seconds=180))
    if rank==0:
        if out.exists():raise FileExistsError(out)
        out.mkdir()
    dist.barrier()
    log=(out/f'rank{rank}.jsonl').open('x',buffering=1)
    def emit(event,**kw):
        line=json.dumps({'rank':rank,'event':event,**kw});log.write(line+'\n')
        if rank==0:print(line,flush=True)
    records=[]
    try:
        t.cuda.set_device(local);device=t.device('cuda',local)
        from vllm.third_party import deep_gemm as dg
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8,deepgemm_post_process_fp8_weight_block
        from vllm.third_party.deep_gemm.utils.math import per_block_cast_to_fp8
        dg.set_num_sms(188);dg.set_pdl(True)
        stream=t.cuda.Stream(device=device)
        emit('initialized',sources=observed,baseline_sms=dg.get_num_sms(),PDL=dg.get_pdl(),limits={'relative_l2':.03,'cosine':.999},
            scope='standalone normal dense GEMM+reduction; no batched wo_a/no service/no model quality score')
        for shape_index,(m,n,k) in enumerate(SHAPES):
            generator=t.Generator(device='cpu').manual_seed(1901+shape_index)
            raw_weight=(t.randn((n,k),generator=generator)*.1).to(device,t.bfloat16)
            wq,ws=per_block_cast_to_fp8(raw_weight,use_ue8m0=True,gran_k=128)
            wq,ws=deepgemm_post_process_fp8_weight_block(wq,ws,(128,128),use_e8m0=True)
            weight_before=wq.view(t.uint8).clone();weight_scales_before=ws.clone()
            raw=(t.randn((m,k),generator=generator)*.1).to(device,t.bfloat16)
            aq,ascale=per_token_group_quant_fp8(raw,128,column_major_scales=True,tma_aligned_scales=True,use_ue8m0=True)
            aq_stable=aq.clone();scale_stable=t.empty_strided(ascale.shape,ascale.stride(),dtype=ascale.dtype,device=device);scale_stable.copy_(ascale)
            outputs={sm:t.empty((m,n),dtype=t.bfloat16,device=device) for sm in SMS}
            graphs={};witness={}
            def call(sm):
                with sm_scope(dg,sm):dg.fp8_gemm_nt((aq_stable,scale_stable),(wq,ws),outputs[sm],disable_ue8m0_cast=False)
            with t.inference_mode():
                # Only rank0 first compiles each cache key. Other ranks wait,
                # then load immutable compiled artifacts from this new run cache.
                if rank==0:
                    for sm in SMS:
                        call(sm)
                    t.cuda.synchronize()
                dist.barrier()
                for sm in SMS:
                    stream.wait_stream(t.cuda.current_stream())
                    with t.cuda.stream(stream):
                        for _ in range(2):call(sm)
                    stream.synchronize()
                    graph=t.cuda.CUDAGraph()
                    with t.cuda.graph(graph,stream=stream):call(sm)
                    graphs[sm]=graph
                    if dg.get_num_sms()!=188:raise RuntimeError('capture leaked global SM')
                    witness[sm]=kernel_witness(dg_cache,n,k,sm)
                    emit('compiled',shape=(m,n,k),sm=sm,witness=witness[sm])
                checks=[]
                for generation in (0,1):
                    for pattern in PATTERNS:
                        new=(t.randn((m,k),generator=generator)*(.1+generation*.05)).to(device,t.bfloat16)
                        if pattern=='zero':new.zero_()
                        elif pattern=='skew':new[:,k//4:]=0
                        q,s=per_token_group_quant_fp8(new,128,column_major_scales=True,tma_aligned_scales=True,use_ue8m0=True)
                        aq_stable.copy_(q);scale_stable.copy_(s);t.cuda.synchronize()
                        input_before=aq_stable.view(t.uint8).clone();scales_before=scale_stable.clone()
                        samples={sm:[] for sm in SMS}
                        for repeat in range(3):
                            for sm in (SMS if repeat%2==0 else tuple(reversed(SMS))):
                                with t.cuda.stream(stream):graphs[sm].replay()
                                stream.synchronize();samples[sm].append(outputs[sm].to(device='cpu',copy=True))
                        for sm in SMS:
                            cross=[metric(t,a,b) for a in samples[sm] for b in samples[188]]
                            self_noise=[metric(t,samples[sm][i],samples[sm][0]) for i in (1,2)]
                            with t.cuda.stream(stream):call(sm)
                            stream.synchronize()
                            graph_eager=metric(t,outputs[sm].to(device='cpu',copy=True),samples[sm][0])
                            immutable=bool(t.equal(aq_stable.view(t.uint8),input_before) and t.equal(scale_stable,scales_before))
                            passed=immutable and all(x['passed'] for x in cross+self_noise+[graph_eager])
                            if pattern=='zero':passed=passed and all(not t.count_nonzero(x).item() for x in samples[sm])
                            checks.append({'generation':generation,'pattern':pattern,'sm':sm,'passed':passed,'cross':cross,'self_noise':self_noise,
                                'input_immutable':immutable,'graph_eager':graph_eager})
                timings={sm:[] for sm in SMS}
                normal=(t.randn((m,k),generator=generator)*.1).to(device,t.bfloat16)
                q,s=per_token_group_quant_fp8(normal,128,column_major_scales=True,tma_aligned_scales=True,use_ue8m0=True)
                aq_stable.copy_(q);scale_stable.copy_(s);t.cuda.synchronize()
                # ABBA at device level, GPU timer includes GEMM plus split-K reduction.
                for sample in range(args.samples):
                    for order in (SMS,tuple(reversed(SMS))):
                        for sm in order:
                            dist.barrier();t.cuda.synchronize()
                            with t.cuda.stream(stream):
                                for _ in range(args.warmup):graphs[sm].replay()
                                start,end=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
                                start.record()
                                for _ in range(args.repeat):graphs[sm].replay()
                                end.record()
                            end.synchronize();local_us=start.elapsed_time(end)*1000/args.repeat
                            values=[None]*4;dist.all_gather_object(values,local_us)
                            timings[sm].append({'rank_us':values,'max_rank_us':max(values)})
                medians={sm:statistics.median(x['max_rank_us'] for x in values) for sm,values in timings.items()}
                record={'shape':(m,n,k),'passed':all(x['passed'] for x in checks),'checks':checks,'timings':timings,
                    'median_max_rank_us':medians,'speedup_vs188':{sm:medians[188]/v for sm,v in medians.items()},'witness':witness,
                    'global_SM_restored':dg.get_num_sms()==188}
                record['weights_immutable']=bool(t.equal(wq.view(t.uint8),weight_before) and t.equal(ws,weight_scales_before))
                record['passed']=record['passed'] and record['weights_immutable'] and record['global_SM_restored']
                records.append(record);emit('shape_complete',**record)
            del graphs,outputs,wq,ws,aq_stable,scale_stable,raw_weight,raw
            t.cuda.synchronize();dist.barrier()
        gathered=[None]*4;dist.all_gather_object(gathered,records)
        if rank==0:
            (out/'summary.json').write_text(json.dumps({'passed':all(x['passed'] for rr in gathered for x in rr),'sources':observed,
                'records_by_rank':gathered,'physical_gpus':[0,1,2,3],'full_model_qualified':False,'throughput_score':None},indent=2))
        emit('complete',passed=all(x['passed'] for rr in gathered for x in rr))
        passed=all(x['passed'] for rr in gathered for x in rr)
    except BaseException:
        emit('failure',traceback=traceback.format_exc());raise
    finally:
        log.close()
        dist.destroy_process_group()
    if not passed:raise SystemExit(3)


if __name__=='__main__':main()
