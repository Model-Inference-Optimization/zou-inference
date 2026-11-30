"""Independent GPU correctness/latency gate. Parent controls GPU scheduling.

Do not run concurrently with the current service. No service is signaled here.
"""
import argparse,json,math,os,statistics,subprocess,time
from pathlib import Path


def ensure_free():
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("4","5","6","7"):
        raise RuntimeError("Set exactly one physical task3 GPU 4,5,6,7")
    p=subprocess.run(["nvidia-smi","-i","4,5,6,7","--query-compute-apps=pid",
                      "--format=csv,noheader,nounits"],capture_output=True,text=True,check=True)
    if p.stdout.strip():
        raise RuntimeError("Task3 GPUs have compute processes; no GPU test was started: "+p.stdout.strip())


def pack(rows,page,device):
    pages=math.ceil(rows/page)
    original=torch.randn(pages,page,512,device=device,dtype=torch.float32)*0.3
    x=original[...,:448].reshape(pages,page,7,64)
    exponent=torch.ceil(torch.log2(x.abs().amax(-1).clamp_min(1e-10)/448.))
    scale=torch.pow(2.,exponent)
    quant=(x/scale.unsqueeze(-1)).clamp(-448,448).to(torch.float8_e4m3fn)
    rope=original[...,448:].to(torch.bfloat16).contiguous()
    raw=torch.zeros((pages,page*584),device=device,dtype=torch.uint8)
    data=raw[:,:page*576].view(pages,page,576)
    data[...,:448]=quant.reshape(pages,page,448).view(torch.uint8)
    data[...,448:]=rope.view(torch.uint8)
    raw[:,page*576:].view(pages,page,8)[...,:7]=(exponent+127).to(torch.uint8)
    ref=torch.cat([(quant.float()*scale.unsqueeze(-1)).reshape(pages,page,448),rope.float()],-1)
    return raw.view(pages,page,584),ref.reshape(-1,512)


def metric(got,ref):
    a,b=got.float().flatten(),ref.float().flatten()
    na,nb=a.norm(),b.norm()
    rel=((a-b).norm()/(nb+1e-12)).item()
    cos=((a@b)/(na*nb+1e-12)).item() if nb.item() else float(na.item()==0)
    return dict(relative_l2=rel,cosine=cos,max_abs=(a-b).abs().max().item(),
                passed=bool(torch.isfinite(a).all().item()) and rel<=0.03 and cos>=0.999)


def latency(fn,repeats):
    for _ in range(3):fn()
    torch.cuda.synchronize()
    times=[]
    for _ in range(repeats):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();fn();b.record();b.synchronize();times.append(a.elapsed_time(b))
    return statistics.median(times)


def one_case(lengths,prefixes,replays,repeats):
    from flashinfer.mla import SparseMLASm120Wrapper
    from kernel import run,make_tiles
    device="cuda:0"
    # Two decode requests precede prefills; q is already the prefill view.
    starts=[0,3,7]
    for n in lengths:starts.append(starts[-1]+n)
    rows=sum(lengths);reqs=len(lengths)+2
    cu=torch.tensor(starts,device=device,dtype=torch.int32)
    seq=torch.tensor([19,45]+[p+n for p,n in zip(prefixes,lengths)],device=device,dtype=torch.int32)
    replay=torch.tensor([0,0]+replays,device=device,dtype=torch.int32)
    valid=torch.ones(rows+7,device=device,dtype=torch.bool)
    valid[7::127]=False
    valid[8::211]=False
    max_seq=max(p+n for p,n in zip(prefixes,lengths))
    main_logical_pages=math.ceil(max_seq/256)
    main_phys_per_req=math.ceil((max(lengths)+128+512)/256)
    extra_per_req=math.ceil(max_seq/128/2)
    main_bt=torch.empty(reqs,main_logical_pages,device=device,dtype=torch.int32)
    extra_bt=torch.empty(reqs,extra_per_req,device=device,dtype=torch.int32)
    for req in range(reqs):
        perm=torch.randperm(main_phys_per_req,device=device)
        main_bt[req]=req*main_phys_per_req+perm[torch.arange(main_logical_pages,device=device)%main_phys_per_req]
        extra_bt[req]=req*extra_per_req+torch.randperm(extra_per_req,device=device)
    main,main_ref=pack(reqs*main_phys_per_req*256,256,device)
    extra,extra_ref=pack(reqs*extra_per_req*2,2,device)
    ids=[];positions=[]
    for i,(n,p) in enumerate(zip(lengths,prefixes)):
        ids.extend([i+2]*n);positions.extend(range(p,p+n))
    rid=torch.tensor(ids,device=device,dtype=torch.long)
    pos=torch.tensor(positions,device=device,dtype=torch.int32)
    row_valid=valid[7:]
    swstart=torch.maximum(torch.maximum(pos-127,torch.zeros_like(pos)),replay[rid])
    swlen=(pos+1-swstart).clamp_min(0)
    swlen=torch.where(row_valid,swlen,0).to(torch.int32)
    cols=torch.arange(128,device=device)
    logical=swstart[:,None]+cols
    main_idx=main_bt[rid[:,None],(logical//256).clamp_max(main_logical_pages-1)].to(torch.long)*256+logical%256
    main_idx=torch.where(cols[None,:]<swlen[:,None],main_idx,-1).to(torch.int32)
    width=math.ceil(math.ceil(max_seq/128)/64)*64
    elen=torch.where(row_valid,(pos+1)//128,0).to(torch.int32)
    ec=torch.arange(width,device=device)
    extra_idx=extra_bt[rid[:,None],(ec//2).clamp_max(extra_per_req-1)].to(torch.long)*2+ec%2
    extra_idx=torch.where(ec[None,:]<elen[:,None],extra_idx,-1).to(torch.int32)
    q=torch.randn(rows,64,512,device=device,dtype=torch.bfloat16)*0.3
    sink=torch.linspace(-2.,3.,64,device=device)
    buffers=[torch.full((rows+3,64,512),-99.,device=device,dtype=torch.bfloat16) for _ in range(2)]
    native,output=[x[:rows] for x in buffers]
    lse=torch.empty(rows,64,device=device,dtype=torch.float32)
    native_lse=torch.empty_like(lse)
    tiles=torch.tensor(make_tiles(starts,2,4),device=device,dtype=torch.int32)
    wrapper=SparseMLASm120Wrapper(device=device)
    def baseline():
        wrapper.run(q,main,main_idx,native,512**-0.5,topk_length=swlen,
            attn_sink=sink,extra_kv_cache=extra,extra_indices=extra_idx,
            extra_topk_length=elen,out_lse=native_lse)
    def candidate():
        run(q,main,extra,main_bt,extra_bt,tiles,cu,seq,replay,valid,sink,output,
            num_decode_tokens=7,lse=lse)
    baseline();candidate();torch.cuda.synchronize()
    rec={"query_lengths":lengths,"prefix_tokens":prefixes,"replay_start":replays,
         "rows":rows,"candidate_vs_masked_dual":metric(output,native)}
    sample=sorted(set([0,1,2,rows-1,rows//2]+[n for n in (126,127,128,129,254,255,256) if n<rows]))
    si=torch.tensor(sample,device=device)
    keys=torch.cat([main_ref[main_idx[si].clamp_min(0).long()],extra_ref[extra_idx[si].clamp_min(0).long()]],1)
    mask=torch.cat([main_idx[si]>=0,extra_idx[si]>=0],1)
    score=torch.einsum("rhd,rkd->rhk",q[si].float(),keys)*512**-0.5
    score=score.masked_fill(~mask[:,None,:],-float("inf"))
    all_logits=torch.cat([score,sink[None,:,None].expand(len(sample),-1,1)],-1)
    probs=torch.softmax(all_logits,-1)[...,:keys.shape[1]]
    oracle=torch.einsum("rhk,rkd->rhd",probs,keys)
    rec["candidate_vs_fp32_oracle"]=metric(output[si],oracle)
    rec["native_vs_fp32_oracle"]=metric(native[si],oracle)
    oracle_lse=torch.logsumexp(all_logits,-1)/math.log(2)
    v=row_valid[si]
    rec["lse_max_abs_valid"]=(lse[si][v]-oracle_lse[v]).abs().max().item()
    rec["invalid_zero"]=bool((output[~row_valid]==0).all().item())
    rec["sentinels_unchanged"]=all(bool((b[rows:]==-99).all().item()) for b in buffers)
    rec["native_ms"]=latency(baseline,repeats)
    rec["candidate_ms"]=latency(candidate,repeats)
    rec["speedup"]=rec["native_ms"]/rec["candidate_ms"]
    # Graph replay uses changed Q and changed validity, never relies on stale metadata.
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):candidate()
    q.copy_(torch.randn_like(q)*0.3)
    baseline();graph.replay();torch.cuda.synchronize()
    rec["changed_q_graph_vs_native"]=metric(output,native)
    rec["candidate_graph_ms"]=latency(graph.replay,repeats)
    rec["passed"]=all(rec[k]["passed"] for k in ("candidate_vs_masked_dual","candidate_vs_fp32_oracle","changed_q_graph_vs_native")) and rec["invalid_zero"] and rec["sentinels_unchanged"] and rec["lse_max_abs_valid"]<0.02
    return rec


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--allow-gpu-run",action="store_true")
    ap.add_argument("--rows",default="129,1024,4096")
    ap.add_argument("--repeats",type=int,default=5)
    ap.add_argument("--output",required=True)
    a=ap.parse_args()
    if not a.allow_gpu_run:raise RuntimeError("Explicit --allow-gpu-run required")
    out=Path(a.output)
    if out.exists():raise RuntimeError("Refusing to overwrite gate evidence")
    ensure_free()
    global torch
    import torch
    assert torch.cuda.get_device_capability()[0]==12
    torch.manual_seed(1281411)
    result={"created_epoch_s":time.time(),"gpu":os.environ["CUDA_VISIBLE_DEVICES"],
            "candidate":"c128_querygroup_20261114","passed":True,"cases":[]}
    cases=[([int(n),17],[126976,131000],[0,130990]) for n in a.rows.split(",")]
    cases += [([129,17],[0,123],[0,128]),([129,17],[255,8000],[250,0])]
    for ls,ps,rs in cases:
        rec=one_case(ls,ps,rs,a.repeats)
        result["cases"].append(rec);result["passed"] &= rec["passed"]
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(rec),flush=True)
    raise SystemExit(0 if result["passed"] else 1)

if __name__=="__main__":main()
