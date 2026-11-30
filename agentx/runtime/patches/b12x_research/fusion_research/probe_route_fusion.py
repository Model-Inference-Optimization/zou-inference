"""Single-device genuine CUDA route fusion qualification and microbenchmark."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-gpu",action="store_true")
    p.add_argument("--tokens",default="128,512,4096")
    p.add_argument("--iterations",type=int,default=30)
    p.add_argument("--results",type=Path,required=True)
    a=p.parse_args()
    if not a.run_gpu or os.environ.get("CUDA_VISIBLE_DEVICES")!="4":
        raise SystemExit("Requires --run-gpu and CUDA_VISIBLE_DEVICES=4")
    if a.results.exists():raise SystemExit("Results must be new")
    busy=subprocess.check_output(["nvidia-smi","-i","4","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).strip()
    if busy:raise SystemExit("GPU4 has active compute processes: "+busy)
    if a.iterations<1:raise SystemExit("positive iterations required")
    parent=Path(__file__).resolve().parent.parent
    sys.path.insert(0,str(parent))
    sys.path.insert(0,str(parent/"planner_research"))
    import torch
    from b12x.moe import fused_moe
    import fusion_entry
    from b12x_ep_adapter_v2 import remap_routes_into
    from ownership_planner import make_caps
    fusion_entry.install_dispatch()
    torch.cuda.set_device(0)
    device=torch.device("cuda",0)
    E,L,H,I,K=256,64,4096,2048,6
    torch.manual_seed(17031)
    w1=torch.randint(0,256,(L,2*I,H//2),dtype=torch.uint8,device=device)
    w2=torch.randint(0,256,(L,H,I//2),dtype=torch.uint8,device=device)
    for w in (w1,w2):
        magnitude=w&0x77
        nonzero=(magnitude|magnitude>>1|magnitude>>2)&0x11
        w.bitwise_and_(0x77|(nonzero<<3))
    ones=torch.ones(L,device=device)
    wp=fused_moe.plan_weights(quant_modes="w4a8_mx",source_format="fp4_e8m0_k32",activation="silu",params_dtype=torch.bfloat16,num_experts=L,hidden_size=H,intermediate_size=I,w13_layout="w31")
    prepared=fused_moe.prepare_weights(plan=wp,w1_fp4=w1,w2_fp4=w2,
        w1_blockscale=torch.full((L,2*I,H//32),120,dtype=torch.uint8,device=device),
        w2_blockscale=torch.full((L,H,I//32),120,dtype=torch.uint8,device=device),
        w1_global_scale=ones,w2_global_scale=ones,a1_gscale=ones,a2_gscale=ones,params_dtype=torch.bfloat16)
    mapping=torch.full((E,),-1,dtype=torch.int32,device=device)
    mapping[torch.arange(1,E,4,device=device)]=torch.arange(L,dtype=torch.int32,device=device)
    records=[]
    def compare(reference,actual):
        x,y=reference.float(),actual.float()
        zero=not torch.count_nonzero(x).item() and not torch.count_nonzero(y).item()
        result={"relative_l2":float((x-y).norm()/x.norm().clamp_min(1e-8)),
                "cosine":1.0 if zero else float(torch.nn.functional.cosine_similarity(x.flatten(),y.flatten(),dim=0)),
                "finite":bool(torch.isfinite(y).all())}
        if not(result["finite"] and result["relative_l2"]<=.03 and result["cosine"]>=.999):raise AssertionError(result)
        return result
    def timing(graph):
        samples=[]
        for _ in range(5):
            b,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            b.record()
            for _ in range(a.iterations):graph.replay()
            e.record();e.synchronize();samples.append(b.elapsed_time(e)/a.iterations)
        return {"median_ms":statistics.median(samples),"samples_ms":samples}
    for M in map(int,a.tokens.split(",")):
        x=torch.randn(M,H,dtype=torch.bfloat16,device=device)*.25
        gids=torch.rand(M,E,device=device).topk(K,dim=-1).indices.to(torch.int32)
        weights=torch.rand(M,K,device=device);weights/=weights.sum(-1,keepdim=True)
        local_ids=torch.empty_like(gids);local_weights=torch.empty_like(weights)
        base=fused_moe.Caps(max_tokens=M,num_topk=K,device=device,weight_plan=prepared.plan,
            core_token_counts=(M,),route_num_experts=0,quant_mode="w4a8_mx",frozen=True,deterministic_output=False)
        caps,decision=make_caps(base,global_experts=E,strategy="ownership")
        plan=fused_moe.plan(caps)
        if plan.launch_plan.implementation!="dynamic":raise ValueError("Use dynamic M>8 cases")
        scratch_a=torch.empty(plan.scratch_specs()[0].shape,dtype=torch.uint8,device=device)
        scratch_b=torch.empty_like(scratch_a)
        ref=torch.empty_like(x);out=torch.empty_like(x)
        old_binding=fused_moe.bind(plan,scratch=scratch_a,a=x,experts=prepared,topk_weights=local_weights,topk_ids=local_ids,output=ref,input_scales_static=True)
        new_binding=fused_moe.bind(plan,scratch=scratch_b,a=x,experts=prepared,topk_weights=weights,topk_ids=gids,output=out,input_scales_static=True)
        def baseline():
            remap_routes_into(gids,weights,mapping,local_ids,local_weights,L)
            fused_moe.run(binding=old_binding)
        def candidate():fusion_entry.run(new_binding,mapping)
        for _ in range(3):baseline();candidate()
        torch.cuda.synchronize()
        original_ids=gids.clone()
        checks={}
        for name in ("random","nonlocal_only","invalid_global","skew_to_one"):
            if name=="random":gids.copy_(original_ids)
            elif name=="nonlocal_only":gids.copy_(original_ids//4*4)
            elif name=="invalid_global":gids[:,::2]=-1;gids[:,1::2]=E+5
            else:gids.fill_(1)
            scratch_a.fill_(0xA5);scratch_b.fill_(0x5A);out.fill_(float("nan"))
            baseline();candidate();torch.cuda.synchronize()
            checks[name]=compare(ref,out)
        gids.copy_(original_ids)
        baseline();candidate();torch.cuda.synchronize()
        old_graph,new_graph=torch.cuda.CUDAGraph(),torch.cuda.CUDAGraph()
        with torch.cuda.graph(old_graph):baseline()
        with torch.cuda.graph(new_graph):candidate()
        # Change both routing and ownership without recapture. Every valid
        # expert remains mapped once; changes must be read as runtime operands.
        for step in (1,2):
            gids.copy_((original_ids+step)%E)
            mapping.copy_(mapping.roll(1))
            new_graph.replay();torch.cuda.synchronize();captured=out.clone()
            baseline();candidate();torch.cuda.synchronize()
            checks[f"graph_step_{step}"]=compare(ref,captured)
            checks[f"eager_step_{step}"]=compare(ref,out)
        row={"M":M,"geometry":{"E":E,"local_E":L,"H":H,"I":I,"topk":K},
             "plan":decision.to_dict(),"checks":checks,"baseline":timing(old_graph),"fused":timing(new_graph),
             "route_buffer_bytes_removed":M*K*8}
        records.append(row);print(json.dumps(row),flush=True)
    a.results.mkdir(parents=True,exist_ok=False)
    report={"status":"gpu_operator_and_microbenchmark_passed","service_score":None,
            "measurement":"synthetic local experts; includes baseline remap; excludes inter-GPU communication and model",
            "records":records,"fusion_sources":fusion_entry.verify_sources(),
            "harness_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (a.results/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":main()
