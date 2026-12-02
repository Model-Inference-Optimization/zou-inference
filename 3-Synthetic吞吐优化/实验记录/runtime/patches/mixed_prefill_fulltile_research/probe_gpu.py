"""Unrun, bounded SM120 C4A FullTile numerical + latency gate.
Run only after task3 service is stopped and the selected GPU is free.
Uses official FlashInfer SparseMLASm120Wrapper, no installed-code mutation.
"""
import argparse, json, math, os, statistics, time
from pathlib import Path
import torch
from policy import PrefillContract, fulltile_eligible

def metrics(got, ref):
    a,b=got.float().flatten(),ref.float().flatten()
    na,nb=torch.linalg.vector_norm(a),torch.linalg.vector_norm(b)
    rel=(torch.linalg.vector_norm(a-b)/(nb+1e-12)).item()
    cos=((a@b)/(na*nb+1e-12)).item() if nb.item()>0 else (1. if na.item()==0 else 0.)
    return {"relative_l2":rel,"cosine":cos,"max_abs":(a-b).abs().max().item(),
            "finite":bool(torch.isfinite(a).all().item()),
            "passed":rel<=0.03 and cos>=0.999 and bool(torch.isfinite(a).all().item())}

def pack(rows, page_size, device):
    # FlashMLA DSv4 footer ABI: page_size*576 data then page_size*8 scales.
    pages=math.ceil(rows/page_size)
    original=torch.randn(pages,page_size,512,device=device,dtype=torch.float32)*0.3
    x=original[...,:448].reshape(pages,page_size,7,64)
    exponent=torch.ceil(torch.log2(x.abs().amax(-1).clamp_min(1e-10)/448.))
    scale=torch.pow(2.,exponent)
    quant=(x/scale.unsqueeze(-1)).clamp(-448,448).to(torch.float8_e4m3fn)
    rope=original[...,448:].to(torch.bfloat16).contiguous()
    raw=torch.zeros((pages,page_size*584),device=device,dtype=torch.uint8)
    data=raw[:,:page_size*576].view(pages,page_size,576)
    data[...,:448]=quant.reshape(pages,page_size,448).view(torch.uint8)
    data[...,448:]=rope.view(torch.uint8)
    footer=raw[:,page_size*576:].view(pages,page_size,8)
    footer[...,:7]=(exponent+127).to(torch.uint8)
    ref=torch.cat([(quant.float()*scale.unsqueeze(-1)).reshape(pages,page_size,448),rope.float()],-1)
    return raw.view(pages,page_size,584),ref.reshape(-1,512)

def latency(fn,repeats):
    values=[]
    for _ in range(3):fn()
    torch.cuda.synchronize()
    for _ in range(repeats):
        s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        s.record();fn();e.record();e.synchronize();values.append(s.elapsed_time(e))
    return statistics.median(values)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--rows",default="128,129,1024,4097,8192")
    ap.add_argument("--repeats",type=int,default=7)
    ap.add_argument("--output",required=True)
    args=ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("4","5","6","7"):
        raise RuntimeError("Run on exactly one task3 physical GPU via CUDA_VISIBLE_DEVICES=4..7")
    from flashinfer.mla import SparseMLASm120Wrapper, trtllm_batch_decode_sparse_mla_dsv4
    device=torch.device("cuda:0")
    assert torch.cuda.get_device_capability(device)[0]==12
    torch.manual_seed(3000)
    result={"created_epoch_s":time.time(),"rows":[],"context_tokens":131072,
            "visible_gpu":os.environ["CUDA_VISIBLE_DEVICES"],"passed":True,
            "contract":"C4A only; BF16 Q, packed FP8 DSv4 KV; unchanged hybrid numerical route"}
    for rows in [int(x) for x in args.rows.split(",")]:
        if rows<=64:raise ValueError("Use >64 rows to force prefill rather than decode policy")
        reqs=math.ceil(rows/4096)
        main_per_req=4096+128
        extra_per_req=32768
        main,main_ref=pack(reqs*main_per_req,256,device)
        extra,extra_ref=pack(reqs*extra_per_req,64,device)
        q=torch.randn((rows,64,512),device=device,dtype=torch.bfloat16)*0.3
        token=torch.arange(rows,device=device)
        rid=token//4096
        offsets=token%4096
        idx=(rid[:,None]*main_per_req+offsets[:,None]+torch.arange(128,device=device)[None,:]).to(torch.int32).contiguous()
        # A deterministic permutation produces 512 unique C4 keys per row.
        j=torch.arange(512,device=device)
        extra_idx=(rid[:,None]*extra_per_req+((j[None,:]*61+offsets[:,None]*17)%extra_per_req)).to(torch.int32).contiguous()
        masked_extra_idx=extra_idx
        full_extra_idx=extra_idx
        ml=torch.full((rows,),128,dtype=torch.int32,device=device)
        el=torch.full((rows,),512,dtype=torch.int32,device=device)
        sink=torch.linspace(-1.,1.,64,device=device,dtype=torch.float32)
        a_store=torch.full((rows+3,64,512),-99.,device=device,dtype=torch.bfloat16)
        b_store=torch.full_like(a_store,-99.)
        c_store=torch.full_like(a_store,-99.)
        a,b,c=a_store[:rows],b_store[:rows],c_store[:rows]
        la=torch.empty(rows,64,device=device,dtype=torch.float32)
        lb=torch.empty_like(la)
        masked=SparseMLASm120Wrapper(device=device)
        full=SparseMLASm120Wrapper(device=device)
        def run_masked():
            masked.run(q,main,idx,a,1/math.sqrt(512),topk_length=ml,attn_sink=sink,
                       extra_kv_cache=extra,extra_indices=masked_extra_idx,extra_topk_length=el,out_lse=la)
        def run_full():
            full.run(q,main,idx,b,1/math.sqrt(512),attn_sink=sink,
                     extra_kv_cache=extra,extra_indices=full_extra_idx,out_lse=lb)
        workspace=torch.empty(128*1024*1024,dtype=torch.uint8,device=device)
        def run_public():
            trtllm_batch_decode_sparse_mla_dsv4(q,main,workspace,sparse_indices=idx,
                compressed_kv_cache=extra,out=c,bmm1_scale=1/math.sqrt(512),sinks=sink,
                kv_layout="NHD",swa_topk_lens=ml,extra_sparse_indices=masked_extra_idx,
                extra_sparse_topk_lens=el)
        run_masked();run_full();run_public();torch.cuda.synchronize()
        record={"rows":rows,"reqs":reqs,"full_vs_masked":metrics(b,a),
                "masked_vs_current_public":metrics(a,c),"lse_max_abs":(la-lb).abs().max().item()}
        # Dense BF16-oracle samples decoded from exactly the same FP8 cache.
        sample=torch.tensor(sorted(set([0,rows//2,rows-1])),device=device)
        keys=torch.cat([main_ref[idx[sample].long()],extra_ref[extra_idx[sample].long()]],1)
        logits=torch.einsum("rhd,rkd->rhk",q[sample].float(),keys)/math.sqrt(512)
        weights=torch.softmax(torch.cat([logits,sink[None,:,None].expand(len(sample),-1,1)],-1),-1)[...,:640]
        dense=torch.einsum("rhk,rkd->rhd",weights,keys)
        record["full_vs_dense_sample"]=metrics(b[sample],dense)
        record["masked_vs_dense_sample"]=metrics(a[sample],dense)
        record["eager_masked_ms"]=latency(run_masked,args.repeats)
        record["eager_fulltile_ms"]=latency(run_full,args.repeats)
        record["speedup"]=record["eager_masked_ms"]/record["eager_fulltile_ms"]
        # Graph uses the same tensors but replay after replacing Q, so a frozen
        # output or a stale descriptor cannot pass merely by repeating input.
        for _ in range(2):run_full()
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):run_full()
        q.copy_(torch.randn_like(q)*0.3)
        run_masked();graph.replay();torch.cuda.synchronize()
        record["graph_changed_q"]=metrics(b,a)
        record["graph_fulltile_ms"]=latency(graph.replay,args.repeats)
        # Full-tile is still required to mask -1 encoded slots, including an
        # entirely invalid output row. Do not replace these slots with valid KV.
        idx[0].fill_(-1);extra_idx[0].fill_(-1)
        extra_idx[-1,::7]=-1
        run_masked();run_full();torch.cuda.synchronize()
        record["negative_slots"]=metrics(b,a)
        record["empty_row_exact_zero"]=bool((b[0]==0).all().item())
        record["out_sentinels_unchanged"]=bool((a_store[rows:]==-99).all().item() and
            (b_store[rows:]==-99).all().item() and (c_store[rows:]==-99).all().item())
        # Actual padding contract: native mapping retains positive compressed
        # indices and sets only lens=0. The task3 map must encode -1 as well
        # before FullTile drops the lengths.
        from mapping import compute_global_topk_indices_and_lens
        valid=torch.ones(rows,device=device,dtype=torch.bool)
        valid[::127]=False
        local=torch.where(masked_extra_idx>=0,
            masked_extra_idx-rid[:,None]*extra_per_req,-1).to(torch.int32)
        table=(torch.arange(extra_per_req//64,device=device)[None,:]+
            torch.arange(reqs,device=device)[:,None]*(extra_per_req//64)).to(torch.int32)
        full_extra_idx,new_lens=compute_global_topk_indices_and_lens(
            local,rid.to(torch.int32),table,64,valid)
        expected=torch.where(valid[:,None]&(masked_extra_idx>=0),masked_extra_idx,-1)
        record["fused_map_indices_exact"]=bool((full_extra_idx==expected).all().item())
        record["fused_map_lens_exact"]=bool((new_lens==((local>=0)&valid[:,None]).sum(-1)).all().item())
        idx[~valid]=-1;ml[~valid]=0;el[~valid]=0
        run_masked();run_full();torch.cuda.synchronize()
        record["real_padding_contract"]=metrics(b,a)
        record["real_padding_output_zero"]=bool((b[~valid]==0).all().item())
        # Check the actual selected CUDA names once; no claim that removing
        # lengths selected FullTile without observing the kernel.
        if not result.get("kernel_selection"):
            activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=activities) as prof:run_masked();run_full()
            names=sorted(set(e.name for e in prof.events() if "sparse_mla_prefill_mg_dual" in e.name))
            result["kernel_selection"]=names
            result["fulltile_kernel_observed"]=any("fulltile_kernel" in n for n in names)
            result["masked_kernel_observed"]=any("dual_kernel" in n and "fulltile" not in n for n in names)
        checks=[v["passed"] for k,v in record.items() if isinstance(v,dict) and "passed" in v]
        record["passed"]=(all(checks) and record["empty_row_exact_zero"] and
            record["out_sentinels_unchanged"] and record["fused_map_indices_exact"] and
            record["fused_map_lens_exact"] and record["real_padding_output_zero"])
        result["passed"] &= record["passed"]
        result["rows"].append(record)
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        Path(args.output).write_text(json.dumps(result,indent=2))
        print(json.dumps(record),flush=True)
        del q,a,b,c,a_store,b_store,c_store,main,extra,main_ref,extra_ref,masked,full,graph,workspace
        torch.cuda.empty_cache()
    result["passed"] &= result.get("fulltile_kernel_observed",False) and result.get("masked_kernel_observed",False)
    Path(args.output).write_text(json.dumps(result,indent=2))
    if not result["passed"]:raise SystemExit(2)

if __name__=="__main__":main()
