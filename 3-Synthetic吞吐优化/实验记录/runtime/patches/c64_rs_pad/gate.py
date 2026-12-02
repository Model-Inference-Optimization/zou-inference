from pathlib import Path
import argparse,json,os,sys,statistics,hashlib,datetime
P=Path(__file__).resolve().parent;R=P.parents[2]
sys.path.insert(0,str(P.parent))
COUNTS=[(80,75,70,75),(160,155,150,145),(2120,2080,2090,2040),(4175,4175,4175,4170),(8270,8270,8270,8260)]
def metric(torch,a,b):
    x=a.float().reshape(-1);y=b.float().reshape(-1)
    rel=float(torch.linalg.vector_norm(x-y)/torch.linalg.vector_norm(y).clamp_min(1e-20))
    cos=float(torch.dot(x,y)/(torch.linalg.vector_norm(x)*torch.linalg.vector_norm(y)).clamp_min(1e-20)) if torch.count_nonzero(y) else float(torch.equal(x,y))
    return dict(relative_l2=rel,cosine=cos,max_abs=float((x-y).abs().max()),passed=bool(torch.isfinite(x).all()) and rel<=.03 and cos>=.999,bit_exact=bool(torch.equal(a.view(torch.int16),b.view(torch.int16))))
def values(torch,rows,contributor,generation,pattern):
    col=torch.arange(4096)[None,:];row=torch.arange(rows)[:,None]
    if pattern=='zero':return torch.zeros((rows,4096),dtype=torch.bfloat16)
    code=(row*13+col*7+generation*11+contributor*17)%63-31
    if pattern=='random':return (code.float()/29).to(torch.bfloat16)
    if pattern=='rank_distinct':return ((contributor+1)/8+((row+col)%5).float()/32).to(torch.bfloat16)
    if pattern=='skew':return (code.float()/32 if contributor==generation%4 else torch.zeros((rows,4096))).to(torch.bfloat16)
    raise ValueError(pattern)
def main():
    arg=argparse.ArgumentParser();arg.add_argument('--output-dir',required=True);a=arg.parse_args()
    out=Path(a.output_dir).resolve();assert out.is_relative_to(R/'results') and not (out/'started.json').exists()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3' and os.environ.get('WORLD_SIZE')=='4'
    assert not os.environ.get('TASK4_RUNTIME') and not os.environ.get('PYTHONPATH')
    cache=out/'cache';os.environ.update(TRITON_CACHE_DIR=str(cache/'triton'),XDG_CACHE_HOME=str(cache/'xdg'),CUDA_CACHE_PATH=str(cache/'cuda'),VLLM_CACHE_ROOT=str(cache/'vllm'),VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1')
    from c64_rs_pad.source_contract import verify_sources
    pins=verify_sources()
    from c64_rs_pad.policy import plan
    from c64_rs_pad.kernel import execute
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    rank=int(os.environ['RANK']);torch.cuda.set_device(rank);device=torch.device('cuda',rank)
    dist.init_process_group('gloo',timeout=timedelta(seconds=180));group=dist.group.WORLD
    if rank==0:
        out.mkdir(exist_ok=True)
        assert all(q.name=='cache' for q in out.iterdir()),'result directory already contains evidence'
        with (out/'started.json').open('x') as f:json.dump({'pid':os.getpid(),'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},f)
    dist.barrier()
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    comms=[PyNcclCommunicator(group,device=device) for _ in range(2)]
    assert not any(c.disabled for c in comms)
    streams=[torch.cuda.Stream(),torch.cuda.Stream()]
    records=[];allpass=True
    def save(row):
        with (out/f'rank{rank}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    for counts in COUNTS:
        q=plan(counts);assert q.enabled
        n=counts[rank];total=sum(counts);w=max(counts);offset=sum(counts[:rank]);shape=(n,4096)
        inp=torch.empty((total,4096),device=device,dtype=torch.bfloat16)
        raw=[torch.full((n*4096+32,),3.,device=device,dtype=torch.bfloat16) for _ in range(2)]
        owned=[x[16:-16].view(shape) for x in raw]
        refs=[torch.empty(shape,device=device,dtype=torch.bfloat16) for _ in range(2)]
        padded=[torch.empty((4*w,4096),device=device,dtype=torch.bfloat16) for _ in range(2)]
        received=[torch.empty((w,4096),device=device,dtype=torch.bfloat16) for _ in range(2)]
        def candidate(lane):execute(comms[lane],inp,owned[lane],padded[lane],received[lane],counts)
        def original(lane):comms[lane].reduce_scatterv(refs[lane],inp,list(counts))
        inp.zero_();torch.cuda.synchronize()
        for lane in range(2):
            with torch.cuda.stream(streams[lane]):candidate(lane);original(lane)
            streams[lane].synchronize()
        graphs=[]
        for lane in range(2):
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=streams[lane]):candidate(lane)
            graphs.append(g)
        checks=[]
        for generation in range(2):
            for pattern in ['zero','random','rank_distinct','skew']:
                cpu=values(torch,total,rank,generation,pattern)
                inp.copy_(cpu);before=inp.clone();torch.cuda.synchronize()
                oracle_cpu=sum(values(torch,total,c,generation,pattern)[offset:offset+n].float() for c in range(4)).to(torch.bfloat16)
                oracle=oracle_cpu.to(device);torch.cuda.synchronize()
                for lane in range(2):
                    owned[lane].fill_(float('nan'));padded[lane].fill_(float('nan'));received[lane].fill_(float('nan'));torch.cuda.synchronize()
                    with torch.cuda.stream(streams[lane]):original(lane);candidate(lane)
                    streams[lane].synchronize();ref0=refs[lane].clone();cand0=owned[lane].clone();torch.cuda.synchronize()
                    with torch.cuda.stream(streams[lane]):original(lane);candidate(lane)
                    streams[lane].synchronize()
                    comparisons={'cross':metric(torch,owned[lane],refs[lane]),'candidate_oracle':metric(torch,owned[lane],oracle),'original_oracle':metric(torch,refs[lane],oracle),'candidate_self':metric(torch,owned[lane],cand0),'original_self':metric(torch,refs[lane],ref0)}
                    with torch.cuda.stream(streams[lane]):graphs[lane].replay()
                    streams[lane].synchronize();comparisons['graph']=metric(torch,owned[lane],refs[lane])
                    immutable=bool(torch.equal(inp.view(torch.int16),before.view(torch.int16)));guards=bool(torch.all(raw[lane][:16]==3)&torch.all(raw[lane][-16:]==3))
                    zero_padding=True
                    for dest,size in enumerate(counts):
                        if size<w:zero_padding &= bool(torch.all(padded[lane][dest*w+size:(dest+1)*w]==0))
                    ok=immutable and guards and zero_padding and all(x['passed'] for x in comparisons.values())
                    if pattern in ['zero','rank_distinct','skew']:ok &= comparisons['candidate_oracle']['bit_exact'] and comparisons['original_oracle']['bit_exact']
                    checks.append(dict(generation=generation,pattern=pattern,lane=lane,passed=ok,comparisons=comparisons,input_immutable=immutable,output_guards=guards,zero_padding=zero_padding))
        localpass=all(x['passed'] for x in checks);flags=[None]*4;dist.all_gather_object(flags,localpass)
        record=dict(rank=rank,counts=counts,checks=checks,all_rank_pass=all(flags),screen_only=True)
        save(record);allpass &= all(flags)
        if not all(flags):raise RuntimeError('numeric gate failed; no timing promotion')
        timings={}
        def elapsed(operation):
            torch.cuda.synchronize();dist.barrier()
            with torch.cuda.stream(streams[0]):
                for _ in range(5):operation()
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(20):operation()
                end.record()
            end.synchronize();t=start.elapsed_time(end)*1000/20
            data=[None]*4;dist.all_gather_object(data,t);return max(data)
        og=torch.cuda.CUDAGraph()
        with torch.cuda.graph(og,stream=streams[0]):original(0)
        for mode in ['eager','graph']:
            arm0=(lambda:original(0)) if mode=='eager' else og.replay
            arm1=(lambda:candidate(0)) if mode=='eager' else graphs[0].replay
            values_by_arm={0:[],1:[]}
            for arm in [0,1,1,0,0,1,1,0]:values_by_arm[arm].append(elapsed([arm0,arm1][arm]))
            timings[mode]={'baseline_us':values_by_arm[0],'candidate_us':values_by_arm[1],'speedup':statistics.median(values_by_arm[0])/statistics.median(values_by_arm[1])}
        save(dict(rank=rank,counts=counts,timings=timings));records.append(dict(counts=counts,timings=timings));print(json.dumps(dict(rank=rank,counts=counts,passed=localpass,timings=timings)),flush=True)
        del og,graphs,inp,owned,raw,refs,padded,received;torch.cuda.synchronize();dist.barrier()
    if rank==0:(out/'summary.json').write_text(json.dumps(dict(passed=allpass,screen_only=True,full_model_qualified=False,production_DBO_qualified=False,physical_gpus=[0,1,2,3],source_pins=pins,results=records),indent=2))
    dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
