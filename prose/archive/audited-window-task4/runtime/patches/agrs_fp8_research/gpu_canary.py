"""Explicit GPU qualification for source quant + direct byte FC1 frontend.

Synthetic official-format weights; not model throughput or AgRs measurement.
Run only after the coordinator grants an idle allowed GPU. No server/ports.
"""
from __future__ import annotations
import argparse, os, sys, json, subprocess, statistics, hashlib
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-gpu",action="store_true")
    p.add_argument("--gpu",type=int,required=True,choices=(4,5,6,7))
    p.add_argument("--tokens",default="128,512,4096")
    p.add_argument("--iterations",type=int,default=10)
    p.add_argument("--results",type=Path,required=True)
    a=p.parse_args()
    if not a.run_gpu or os.environ.get("CUDA_VISIBLE_DEVICES")!=str(a.gpu):raise SystemExit("Require --run-gpu and matching one allowed CUDA_VISIBLE_DEVICES")
    if a.results.exists():raise SystemExit("Results must be new; preserve prior evidence")
    busy=subprocess.check_output(["nvidia-smi","-i",str(a.gpu),"--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).strip()
    if busy:raise SystemExit("Assigned GPU has compute processes: "+busy)
    root=Path(__file__).resolve().parent
    sys.path[:0]=[str(root),str(root.parent/"b12x_research"),str(root.parent/"b12x_research/fusion_research"),str(root.parent/"b12x_research/planner_research")]
    import torch
    import entry,source_quant,fusion_entry
    from b12x.moe import fused_moe
    from ownership_planner import make_caps
    entry.verify_sources();torch.cuda.set_device(0)
    device=torch.device("cuda",0);torch.manual_seed(17071)
    E,L,H,I,K=256,64,4096,2048,6
    source_quant.warmup()
    w1=torch.randint(0,256,(L,2*I,H//2),dtype=torch.uint8,device=device)
    w2=torch.randint(0,256,(L,H,I//2),dtype=torch.uint8,device=device)
    for w in (w1,w2):
        magnitude=w&0x77;nonzero=(magnitude|magnitude>>1|magnitude>>2)&0x11
        w.bitwise_and_(0x77|(nonzero<<3))
    ones=torch.ones(L,device=device)
    wp=fused_moe.plan_weights(quant_modes="w4a8_mx",source_format="fp4_e8m0_k32",activation="silu",params_dtype=torch.bfloat16,num_experts=L,hidden_size=H,intermediate_size=I,w13_layout="w31")
    prepared=fused_moe.prepare_weights(plan=wp,w1_fp4=w1,w2_fp4=w2,w1_blockscale=torch.full((L,2*I,H//32),120,dtype=torch.uint8,device=device),w2_blockscale=torch.full((L,H,I//32),120,dtype=torch.uint8,device=device),w1_global_scale=ones,w2_global_scale=ones,a1_gscale=ones,a2_gscale=ones,params_dtype=torch.bfloat16)
    mapping=torch.full((E,),-1,dtype=torch.int32,device=device)
    mapping[torch.arange(1,E,4,device=device)]=torch.arange(L,dtype=torch.int32,device=device)
    # Independent normal-range FP8 oracle. Native zero-block scale is 0,
    # unlike quantize_rows clamping/min-amax recipes; test that separately.
    oracle_x=(torch.randn(8,H,device=device)*4).to(torch.bfloat16)
    q,s=source_quant.quantize(oracle_x)
    block=oracle_x.float().reshape(-1,32)
    scale=torch.exp2(torch.ceil(torch.log2(block.abs().amax(1)/448)))
    expected=(block/scale[:,None]).to(torch.float8_e4m3fn).view(torch.uint8).reshape_as(q)
    assert torch.equal(q,expected),"Native source quant payload differs from normal-range oracle"
    expected_s=(torch.log2(scale).to(torch.int32)+127).to(torch.uint8).reshape_as(s)
    assert torch.equal(s,expected_s),"Source quant UE8M0 differs from oracle"
    zero=torch.zeros(2,H,device=device,dtype=torch.bfloat16)
    zeroq,zeros=source_quant.quantize(zero)
    assert not torch.count_nonzero(zeroq).item() and not torch.count_nonzero(zeros).item()
    records=[]
    def compare(ref,out):
        x,y=ref.float(),out.float()
        zero=not torch.count_nonzero(x).item() and not torch.count_nonzero(y).item()
        r={"finite":bool(torch.isfinite(y).all()),"relative_l2":float((x-y).norm()/x.norm().clamp_min(1e-8)),"cosine":1.0 if zero else float(torch.nn.functional.cosine_similarity(x.flatten(),y.flatten(),dim=0))}
        assert r["finite"] and r["relative_l2"]<=.03 and r["cosine"]>=.999,r
        return r
    def time_graph(g):
        samples=[]
        for _ in range(5):
            b,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            b.record()
            for _ in range(a.iterations):g.replay()
            e.record();e.synchronize();samples.append(b.elapsed_time(e)/a.iterations)
        return {"median_ms":statistics.median(samples),"samples_ms":samples}
    for M in map(int,a.tokens.split(",")):
        hidden=torch.randn(M,H,device=device,dtype=torch.bfloat16)*.25
        gids=torch.rand(M,E,device=device).topk(K,dim=-1).indices.to(torch.int32)
        weights=torch.rand(M,K,device=device);weights/=weights.sum(-1,keepdim=True)
        base=fused_moe.Caps(max_tokens=M,num_topk=K,device=device,weight_plan=prepared.plan,core_token_counts=(M,),route_num_experts=0,quant_mode="w4a8_mx",frozen=True,deterministic_output=False)
        caps,decision=make_caps(base,global_experts=E,strategy="ownership")
        plan=fused_moe.plan(caps)
        assert plan.launch_plan.implementation=="dynamic", "Use dynamic token cases for this frontend canary"
        scratch_a=torch.empty(plan.scratch_specs()[0].shape,dtype=torch.uint8,device=device);scratch_b=torch.empty_like(scratch_a)
        ref=torch.empty_like(hidden);out=torch.empty_like(hidden)
        binding=fused_moe.bind(plan,scratch=scratch_a,a=hidden,experts=prepared,topk_weights=weights,topk_ids=gids,output=ref,input_scales_static=True)
        def baseline():return fusion_entry.run(binding,mapping)
        def candidate():
            payload,scales=source_quant.quantize(hidden)
            return entry.run_prequant(plan=plan,scratch=scratch_b,payload=payload,scales=scales,prepared=prepared,topk_weights=weights,topk_ids=gids,output=out,expert_map=mapping)
        for _ in range(2):baseline();candidate()
        torch.cuda.synchronize()
        old_ids=gids.clone();old_hidden=hidden.clone();checks={}
        for name in ("random","zero_blocks","nonlocal_only","invalid_global","skew_to_one"):
            gids.copy_(old_ids);hidden.copy_(old_hidden)
            if name=="zero_blocks":hidden[:,::2]=0;hidden[::2]=0
            elif name=="nonlocal_only":gids.copy_(old_ids//4*4)
            elif name=="invalid_global":gids[:,::2]=-1;gids[:,1::2]=E+5
            elif name=="skew_to_one":gids.fill_(1)
            scratch_a.fill_(0xA5);scratch_b.fill_(0x5A);out.fill_(float("nan"))
            baseline();candidate();torch.cuda.synchronize();checks[name]=compare(ref,out)
        gids.copy_(old_ids);hidden.copy_(old_hidden)
        old_graph,new_graph=torch.cuda.CUDAGraph(),torch.cuda.CUDAGraph()
        with torch.cuda.graph(old_graph):baseline()
        with torch.cuda.graph(new_graph):candidate()
        for step in (1,2):
            hidden.mul_(.75);gids.copy_((old_ids+step)%E);mapping.copy_(mapping.roll(1))
            old_graph.replay();new_graph.replay();torch.cuda.synchronize()
            checks[f"graph_mutation_{step}"]=compare(ref,out)
        row={"tokens":M,"geometry":{"E":E,"local_E":L,"H":H,"I":I,"topk":K},"plan":decision.to_dict(),"checks":checks,"reference_graph":time_graph(old_graph),"prequant_including_source_quant_graph":time_graph(new_graph)}
        records.append(row);print(json.dumps(row),flush=True)
    report={"status":"gpu_operator_canary_passed","model_score":None,"measurement":"synthetic single GPU; source quant+byte frontend; no collective/no model","source_quant_normal_oracle":"bitwise payload+scale","zero_block":"all-zero payload and scale0","records":records,"sources":entry.verify_sources(),"harness_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    a.results.mkdir(parents=True,exist_ok=False)
    (a.results/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":main()
