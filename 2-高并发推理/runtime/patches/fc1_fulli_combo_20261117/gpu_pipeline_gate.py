"""Isolated packet Full-I K128 versus fused or K64 reference; never manages services."""
from __future__ import annotations
import argparse,os,sys,json,subprocess,statistics,hashlib,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-gpu",action="store_true")
    p.add_argument("--gpu",type=int,required=True,choices=range(4,8))
    p.add_argument("--tokens",type=int,nargs="+",default=[320,640],choices=[128,160,256,320,384,512,640])
    p.add_argument("--variant",choices=['n128', 'n256', 'n128_f1s4', 'n128_boths4', 'n256_f1s4', 'n256_boths4'],required=True)
    p.add_argument("--iterations",type=int,default=20)
    p.add_argument("--rounds",type=int,default=9)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--profile",action="store_true")
    p.add_argument("--reference",choices=("fused","fulli-k64"),default="fused")
    args=p.parse_args()
    if not args.run_gpu or os.environ.get("CUDA_VISIBLE_DEVICES")!=str(args.gpu):
        raise SystemExit("Require --run-gpu and exactly one matching visible GPU in 4..7")
    if args.iterations<1 or args.rounds<3:raise SystemExit("Positive iterations and >=3 rounds required")
    if args.results.exists():raise SystemExit("Use a new result directory")
    if not args.results.resolve().is_relative_to(ROOT.parents[2]):
        raise SystemExit("Evidence must stay in task3")
    busy=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-compute-apps=pid",
        "--format=csv,noheader,nounits"],text=True).strip()
    if busy:raise SystemExit("GPU is busy; no service will be signaled: "+busy)
    args.results.mkdir(parents=True,exist_ok=False)
    def emit(stage,data):
        with (args.results/"progress.jsonl").open("a") as f:
            f.write(json.dumps({"at":datetime.now(timezone.utc).isoformat(),"stage":stage,**data})+"\n")
        print(stage,json.dumps(data),flush=True)
    patches=ROOT.parent
    sys.path[:0]=[str(patches),str(patches/"agrs_fp8_research"),
        str(patches/"b12x_research"),str(patches/"b12x_research/fusion_research"),
        str(patches/"b12x_research/planner_research")]
    import importlib
    entry=importlib.import_module("fc1_fulli_combo_20261117."+args.variant+".entry")
    source=entry.verify_sources()
    import torch
    from b12x.moe import fused_moe
    from ownership_planner import make_caps
    from packed_fp8_transport_research.fused import consumer_entry as original
    from packed_fp8_transport_research.fused.source_quant_packet import quantize_packet
    from packed_fp8_transport_research.fused.packet_layout import PacketLayout
    torch.cuda.set_device(0);device=torch.device("cuda",0);torch.manual_seed(171114)
    layout_evidence={"checks":[]}
    E,L,H,I,K=256,64,4096,2048,6
    w1=torch.randint(0,256,(L,2*I,H//2),dtype=torch.uint8,device=device)
    w2=torch.randint(0,256,(L,H,I//2),dtype=torch.uint8,device=device)
    for w in (w1,w2):
        magnitude=w&0x77
        nonzero=(magnitude|magnitude>>1|magnitude>>2)&0x11
        w.bitwise_and_(0x77|(nonzero<<3))
    ones=torch.ones(L,device=device)
    wp=fused_moe.plan_weights(quant_modes="w4a8_mx",source_format="fp4_e8m0_k32",
        activation="silu",params_dtype=torch.bfloat16,num_experts=L,hidden_size=H,
        intermediate_size=I,w13_layout="w31")
    prepared=fused_moe.prepare_weights(plan=wp,w1_fp4=w1,w2_fp4=w2,
        w1_blockscale=torch.full((L,2*I,H//32),120,dtype=torch.uint8,device=device),
        w2_blockscale=torch.full((L,H,I//32),120,dtype=torch.uint8,device=device),
        w1_global_scale=ones,w2_global_scale=ones,a1_gscale=ones,a2_gscale=ones,
        params_dtype=torch.bfloat16)
    candidate_prepared=entry.freeze_shared_input(prepared)
    mapping=torch.full((E,),-1,dtype=torch.int32,device=device)
    mapping[torch.arange(1,E,4,device=device)]=torch.arange(L,dtype=torch.int32,device=device)
    all_cases=[];timings=[]
    for M in args.tokens:
        caps,decision=make_caps(fused_moe.Caps(max_tokens=M,num_topk=K,device=device,
            weight_plan=prepared.plan,core_token_counts=(M,),route_num_experts=0,
            quant_mode="w4a8_mx",frozen=True,deterministic_output=False),
            global_experts=E,strategy="ownership")
        plan=fused_moe.plan(caps)
        assert plan.launch_plan.implementation=="dynamic" and plan.launch_plan.execution.tile_m==16
        scratch_bytes=plan.scratch_specs()[0].shape[0]
        owners=[torch.full((scratch_bytes+8192,),0x6d,dtype=torch.uint8,device=device) for _ in range(2)]
        scratches=[x[4096:-4096] for x in owners]
        output_owners=[torch.full((M*H+4096,),7.5,dtype=torch.bfloat16,device=device) for _ in range(2)]
        outputs=[x[2048:-2048].reshape(M,H) for x in output_owners]
        hidden=torch.randn(M,H,device=device,dtype=torch.bfloat16)*.25
        weights=torch.rand(M,K,device=device);weights/=weights.sum(-1,keepdim=True)
        for id_dtype in (torch.int32,torch.int64):
            ids=torch.rand(M,E,device=device).topk(K,dim=-1).indices.to(id_dtype)
            initial_ids=ids.clone();initial_hidden=hidden.clone()
            packet=quantize_packet(hidden,weights,ids)
            layout=PacketLayout.make(H,K,ids.element_size())
            q,s,w,gids=layout.views(packet)
            binding=fused_moe.bind(plan,scratch=scratches[1],a=outputs[1],experts=candidate_prepared,
                topk_weights=w,topk_ids=gids,output=outputs[1],input_scales_static=True)
            needed=entry.required_intermediate_bytes(binding)
            inter_owners=[torch.full((needed+8192,),0x6d,dtype=torch.uint8,device=device) for _ in range(2)]
            intermediates=[x[4096:-4096] for x in inter_owners]
            def call(which):
                consumer=original if which==0 and args.reference=="fused" else entry
                extra={} if consumer is original else dict(intermediate=intermediates[which],reference=(which==0))
                return consumer.run_packet(plan=plan,scratch=scratches[which],
                    packet=packet,hidden=H,topk=K,id_bytes=ids.element_size(),
                    prepared=prepared if consumer is original else candidate_prepared,output=outputs[which],expert_map=mapping,**extra)
            def compare(name):
                x,y=[o.float() for o in outputs]
                zero=not bool(torch.count_nonzero(x)) and not bool(torch.count_nonzero(y))
                r={"M":M,"id_dtype":str(id_dtype),"case":name,
                    "finite":bool(torch.isfinite(x).all() and torch.isfinite(y).all()),
                    "relative_l2":float((x-y).norm()/x.norm().clamp_min(1e-8)),
                    "cosine":1.0 if zero else float(torch.nn.functional.cosine_similarity(x.flatten(),y.flatten(),dim=0)),
                    "scratch_guards":all(bool((o[:4096]==0x6d).all() and (o[-4096:]==0x6d).all()) for o in owners),
                    "output_guards":all(bool((o[:2048]==7.5).all() and (o[-2048:]==7.5).all()) for o in output_owners)}
                r["intermediate_guards"]=all(bool((o[:4096]==0x6d).all() and (o[-4096:]==0x6d).all()) for o in inter_owners)
                assert r["intermediate_guards"]
                assert r["finite"] and r["relative_l2"]<=.03 and r["cosine"]>=.999 and r["scratch_guards"] and r["output_guards"],r
                all_cases.append(r);emit("numeric_pass",r)
            for name in ("random","zero_blocks","nonlocal_only","invalid_global","skew_one","local_balanced","all_partial_counts"):
                ids.copy_(initial_ids);hidden.copy_(initial_hidden)
                if name=="zero_blocks":hidden[:,::2]=0;hidden[::2]=0
                elif name=="nonlocal_only":ids.copy_(initial_ids//4*4)
                elif name=="invalid_global":ids[:,::2]=-1;ids[:,1::2]=E+5
                elif name=="skew_one":ids.fill_(1)
                elif name=="local_balanced":ids.copy_((torch.arange(M*K,device=device).reshape(M,K)%L*4+1).to(id_dtype))
                elif name=="all_partial_counts":
                    # Experts 0..32 receive 1..33 rows, covering every M16 tail
                    # and both one/two-tile boundaries. Other routes are nonlocal.
                    ids.zero_();start=0
                    for expert,count in enumerate(range(1,34)):
                        ids.view(-1)[start:start+count]=expert*4+1;start+=count
                packet.copy_(quantize_packet(hidden,weights,ids))
                for i in range(2):scratches[i].fill_(0xa5 if i==0 else 0x5a);outputs[i].fill_(float("nan"));call(i)
                torch.cuda.synchronize();compare(name)
                q,s,w,gids=layout.views(packet)
                binding=fused_moe.bind(plan,scratch=scratches[1],a=outputs[1],experts=prepared,
                    topk_weights=w,topk_ids=gids,output=outputs[1],input_scales_static=True)
                cpu_ids=ids.cpu().flatten()
                counts=torch.bincount(((cpu_ids[(cpu_ids>=0)&(cpu_ids<E)&(cpu_ids%4==1)]-1)//4).long(),minlength=L)
                tile_counts=(counts+15)//16
                expected={"M":M,"id_dtype":str(id_dtype),"case":name,
                    "local_routed_rows":int(counts.sum()),"physical_M16_tiles":int(tile_counts.sum()),
                    "FC1_padded_rows":int((tile_counts*16-counts).sum()),
                    "FC1_N128_tasks":int(tile_counts.sum()*16),
                    "row_counts":counts.tolist(),"observed_row_counts":binding.row_counts.cpu().tolist()}
                assert expected["observed_row_counts"]==expected["row_counts"],expected
                emit("routing_and_padding",expected)
            ids.copy_(initial_ids);hidden.copy_(initial_hidden)
            packet.copy_(quantize_packet(hidden,weights,ids))
            graphs=[torch.cuda.CUDAGraph(),torch.cuda.CUDAGraph()]
            for i in range(2):
                call(i);torch.cuda.synchronize()
                with torch.cuda.graph(graphs[i]):call(i)
            for step in (1,2):
                hidden.mul_(.75);ids.copy_((initial_ids+step)%E)
                packet.copy_(quantize_packet(hidden,weights,ids))
                for g in graphs:g.replay()
                torch.cuda.synchronize();compare("graph_live_packet_change_"+str(step))
            hidden.copy_(initial_hidden);ids.copy_(initial_ids)
            packet.copy_(quantize_packet(hidden,weights,ids))
            def timed(graph):
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(args.iterations):graph.replay()
                end.record();end.synchronize()
                return start.elapsed_time(end)/args.iterations
            rows=[]
            for rnd in range(args.rounds):
                order=(0,1) if rnd%2==0 else (1,0)
                row={"round":rnd,"order":list(order)}
                for i in order:
                    for _ in range(3):graphs[i].replay()
                    row["baseline_ms" if i==0 else "candidate_ms"]=timed(graphs[i])
                rows.append(row)
            med0=statistics.median(r["baseline_ms"] for r in rows)
            med1=statistics.median(r["candidate_ms"] for r in rows)
            timing={"M":M,"id_dtype":str(id_dtype),"rounds":rows,
                "baseline_median_ms":med0,"candidate_median_ms":med1,"relative_speedup":med0/med1,
                "baseline_cv":statistics.stdev(r["baseline_ms"] for r in rows)/statistics.mean(r["baseline_ms"] for r in rows),
                "candidate_cv":statistics.stdev(r["candidate_ms"] for r in rows)/statistics.mean(r["candidate_ms"] for r in rows),
                "plan":decision.to_dict()}
            timings.append(timing);emit("timing",timing)
            if args.profile:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                    for g in graphs:g.replay()
                    torch.cuda.synchronize()
                prof.export_chrome_trace(str(args.results/("M"+str(M)+"-"+str(id_dtype).split(".")[-1]+"-trace.json")))
    summary={"status":"single_GPU_fc1_fulli_combo_gate_passed","reference":args.reference,"variant":args.variant,"source":source,
        "model_score":None,"formal_throughput_score":None,"actual_MMA_layout_cases":len(layout_evidence["checks"]),
        "measurement":"same packet ABI; FC1 register epilogue plus full-I FC2 versus fused packet baseline; no model/collective",
        "GPU":args.gpu,"checks":all_cases,"timings":timings,
        "harness_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.results/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    emit("gate_passed",{"cases":len(all_cases),"timings":len(timings)})
if __name__=="__main__":main()
