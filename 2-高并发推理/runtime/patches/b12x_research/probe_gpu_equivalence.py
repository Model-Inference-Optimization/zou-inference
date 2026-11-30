"""OPERATOR-RUN ONLY: synthetic MXFP4/W4A8 EP numerical + graph qualification.

This is NOT a throughput measurement and never loads/replaces model weights.
Run only after the owner confirms an allowed GPU is free:
CUDA_VISIBLE_DEVICES=4 PYTHONPATH=... .venv/bin/python probe_gpu_equivalence.py --run-gpu
The default geometry uses the official H=4096,N=2048,topk=6 and E=16 to bound
memory. Repeat --experts 256 for the official expert cardinality.
"""
from __future__ import annotations
import argparse
import json
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--diagnose-partials", action="store_true")
    parser.add_argument("--tokens", default="1,8,32,192,768")
    args = parser.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not args.run_gpu or visible not in ("4", "5", "6", "7"):
        raise SystemExit("Requires --run-gpu and exactly one authorized CUDA_VISIBLE_DEVICES=4|5|6|7.")
    if args.experts < 8 or args.experts % 4:
        raise SystemExit("--experts must be >=8 and divisible by 4")

    import torch
    from b12x.moe import fused_moe
    from b12x_ep_adapter import remap_routes_into
    torch.cuda.set_device(0)
    torch.manual_seed(17031)
    dev = torch.device("cuda:0")
    E,H,N,K = args.experts,4096,2048,6
    local_e = E//4
    # Packed e2m1 codes and native e8m0 K32 scales, same schema as official MoE.
    w1 = torch.randint(0,256,(E,2*N,H//2),dtype=torch.uint8,device=dev)
    w2 = torch.randint(0,256,(E,H,N//2),dtype=torch.uint8,device=dev)
    s1 = torch.full((E,2*N,H//32),120,dtype=torch.uint8,device=dev)
    s2 = torch.full((E,H,N//32),120,dtype=torch.uint8,device=dev)
    # Match vLLM's signed-zero canonicalization.
    for weight in (w1,w2):
        mag=weight & 0x77
        nz=(mag | (mag >> 1) | (mag >> 2)) & 0x11
        weight.bitwise_and_(0x77 | (nz << 3))

    # B12x repacks weights AND scales in-place: each owner needs a fresh clone.
    def prepare(lo,hi):
        plan = fused_moe.plan_weights(
            quant_modes="w4a8_mx",source_format="fp4_e8m0_k32",
            activation="silu",params_dtype=torch.bfloat16,num_experts=hi-lo,
            hidden_size=H,intermediate_size=N,w13_layout="w31",
        )
        ones=torch.ones(hi-lo,dtype=torch.float32,device=dev)
        return fused_moe.prepare_weights(
            plan=plan,w1_fp4=w1[lo:hi].clone(),w2_fp4=w2[lo:hi].clone(),
            w1_blockscale=s1[lo:hi].clone(),w2_blockscale=s2[lo:hi].clone(),
            w1_global_scale=ones,w2_global_scale=ones,
            a1_gscale=ones,a2_gscale=ones,params_dtype=torch.bfloat16,
        )
    whole=prepare(0,E)
    shards=[prepare(rank*local_e,(rank+1)*local_e) for rank in range(4)]
    maps=[]
    for rank in range(4):
        mapping=torch.full((E,),-1,dtype=torch.int32,device=dev)
        mapping[rank*local_e:(rank+1)*local_e]=torch.arange(local_e,dtype=torch.int32,device=dev)
        maps.append(mapping)

    def binding(experts,tokens,x,ids,weights,out):
        plan=fused_moe.plan(fused_moe.Caps(
            max_tokens=tokens,num_topk=K,device=dev,weight_plan=experts.plan,
            core_token_counts=(tokens,),route_num_experts=0,
            quant_mode="w4a8_mx",frozen=True,deterministic_output=False,
        ))
        if plan.launch_plan.deterministic_output:
            raise RuntimeError("Unqualified deterministic split-output path selected")
        specs=plan.scratch_specs()
        assert len(specs)==1 and specs[0].dtype == torch.uint8
        scratch=torch.empty(specs[0].shape,dtype=torch.uint8,device=dev)
        call=fused_moe.bind(
            plan,scratch=scratch,a=x,experts=experts,topk_weights=weights,
            topk_ids=ids,output=out,input_scales_static=True,
        )
        return plan,scratch,call

    def compare(a,b,label,check=True):
        af,bf=a.float(),b.float()
        rel=float((af-bf).norm()/af.norm().clamp_min(1e-8))
        cos=1.0 if not torch.count_nonzero(af).item() and not torch.count_nonzero(bf).item() else float(torch.nn.functional.cosine_similarity(af.flatten(),bf.flatten(),dim=0))
        mx=float((af-bf).abs().max())
        if check and (not torch.isfinite(b).all() or rel>0.03 or cos<0.999):
            raise AssertionError((label,rel,cos,mx))
        return {"relative_l2":rel,"cosine":cos,"max_abs":mx}

    for tokens in map(int,args.tokens.split(",")):
        x=torch.randn(tokens,H,dtype=torch.bfloat16,device=dev)*0.25
        ids=torch.stack([torch.randperm(E,device=dev)[:K] for _ in range(tokens)]).to(torch.int32)
        weights=torch.rand(tokens,K,dtype=torch.float32,device=dev)
        weights/=weights.sum(dim=-1,keepdim=True)
        out=torch.empty_like(x)
        full_plan,full_scratch,full_call=binding(whole,tokens,x,ids,weights,out)
        locals_=[]
        for rank in range(4):
            lid=torch.empty_like(ids)
            lweight=torch.empty_like(weights)
            partial=torch.empty_like(x)
            plan,scratch,call=binding(shards[rank],tokens,x,lid,lweight,partial)
            locals_.append((lid,lweight,partial,plan,scratch,call))

        def run_local(rank):
            lid,lweight,partial,plan,scratch,call=locals_[rank]
            remap_routes_into(ids,weights,maps[rank],lid,lweight,local_e)
            fused_moe.run(binding=call)
        def run_all():
            fused_moe.run(binding=full_call)
            for rank in range(4):
                run_local(rank)

        # Trigger compilation outside capture, then poison output/scratch and repeat.
        run_all()
        torch.cuda.synchronize()
        for item in locals_:
            item[2].fill_(float("nan"))
            item[4].fill_(0x7f)
        full_scratch.fill_(0x7f)
        out.fill_(float("nan"))
        run_all()
        torch.cuda.synchronize()
        summed=sum(item[2].float() for item in locals_).to(torch.bfloat16)
        eager=compare(out,summed,"eager poisoned scratch")
        if args.diagnose_partials:
            saved_ids=ids.clone()
            saved_full=out.clone()
            partials=[item[2].clone() for item in locals_]
            run_all()
            torch.cuda.synchronize()
            print(json.dumps({
                "tokens":tokens,"diagnostic":"same_kernel_repeat",
                "full":compare(saved_full,out,"full-repeat",check=False),
                "local":[compare(partials[r],locals_[r][2],"local-repeat",check=False) for r in range(4)],
            }),flush=True)
            masked_sum=torch.zeros_like(out,dtype=torch.float32)
            rank_records=[]
            for rank in range(4):
                owns=(saved_ids>=rank*local_e)&(saved_ids<(rank+1)*local_e)
                expected_ids=torch.where(owns,saved_ids-rank*local_e,-1)
                expected_weights=torch.where(owns,weights,0.0)
                assert torch.equal(locals_[rank][0],expected_ids), "GPU route mapping differs from independent ownership mask"
                assert torch.equal(locals_[rank][1],expected_weights), "GPU route weights differ from independent ownership mask"
                # Full prepared E256 weights, global expert IDs retained.
                ids.copy_(torch.where(owns,saved_ids,-1))
                fused_moe.run(binding=full_call)
                torch.cuda.synchronize()
                masked_sum.add_(out.float())
                rank_records.append({
                    "rank":rank,"owned_routes":int(owns.sum()),
                    "local_vs_masked_global":compare(out,partials[rank],"local-vs-masked",check=False),
                })
            decomposition={
                "tokens":tokens,"diagnostic":"partial_decomposition",
                "ranks":rank_records,
                "full_vs_sum_masked_global":compare(saved_full,masked_sum.to(torch.bfloat16),"global-reduction",check=False),
            }
            print(json.dumps(decomposition),flush=True)
            single=[]
            for slot in range(K):
                ids.fill_(-1)
                ids[:,slot].copy_(saved_ids[:,slot])
                run_all()
                torch.cuda.synchronize()
                single_sum=sum(item[2].float() for item in locals_).to(torch.bfloat16)
                single.append({"slot":slot,**compare(out,single_sum,"single-active-route",check=False)})
            print(json.dumps({"tokens":tokens,"diagnostic":"single_active_route","slots":single}),flush=True)
            ids.copy_(saved_ids)
            run_all()
            torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_all()
        # Change routing values with the same pointers; test replay does real remapping.
        ids.copy_((ids+local_e)%E)
        for item in locals_:
            item[2].fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        summed=sum(item[2].float() for item in locals_).to(torch.bfloat16)
        replay=compare(out,summed,"graph changed routes")
        # All routes are nonlocal to rank 0. Stale scratch must not leak output.
        ids.fill_(E-1)
        locals_[0][2].fill_(float("nan"))
        run_local(0)
        torch.cuda.synchronize()
        if torch.count_nonzero(locals_[0][2]).item() != 0:
            raise AssertionError("zero-local partial is not exactly zero")
        print(json.dumps({
            "tokens":tokens,"global_experts":E,"local_experts":local_e,
            "hidden":H,"intermediate":N,"topk":K,
            "full_impl":full_plan.launch_plan.implementation,
            "local_impl":locals_[0][3].launch_plan.implementation,
            "eager":eager,"graph":replay,"zero_local":"PASS",
        }),flush=True)
    print("PASS: synthetic kernel qualification; full official-model canary and formal benchmark still required.")

if __name__=="__main__":
    main()
