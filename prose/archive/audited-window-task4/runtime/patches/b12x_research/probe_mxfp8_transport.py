"""Operator-only GPU probe for the inactive MXFP8 gather reconstruction kernel."""
import argparse,os,json
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-gpu",action="store_true")
    args=p.parse_args()
    if not args.run_gpu or os.environ.get("CUDA_VISIBLE_DEVICES","") not in ("4","5","6","7"):
        raise SystemExit("Requires --run-gpu and exactly one authorized GPU visible.")
    import torch
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize,dequant_mxfp8_to_bf16
    from b12x._lib.intrinsics import quant_dequant_mxfp8_torch
    from b12x_ep_mxfp8_gather import dequant_into
    torch.cuda.set_device(0)
    torch.manual_seed(7301)
    for m in (1,8,32,192,768):
        x=torch.randn(m,4096,device="cuda",dtype=torch.bfloat16)
        x[0,:32]=0
        q,s=mxfp8_e4m3_quantize(x,False)
        out=torch.empty_like(x)
        dequant_into(q,s,out)
        ref=dequant_mxfp8_to_bf16(q,s)
        native=quant_dequant_mxfp8_torch(x).to(torch.bfloat16)
        torch.cuda.synchronize()
        assert torch.equal(out,ref), "Triton reconstruction differs from dequant reference"
        quant_mismatch=int(torch.count_nonzero(out!=native))
        if quant_mismatch:
            raise AssertionError(("FlashInfer and B12x MXFP8 reference disagree",m,quant_mismatch))
        before=out.clone()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dequant_into(q,s,out)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out,before), "Captured reconstruction changed values"
        q.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.count_nonzero(out).item()==0, "Captured reconstruction reads stale values"
        print(json.dumps({"tokens":m,"dequant_exact":True,"quant_reference_exact":True,"graph_replay":True,"source_mutation":True}),flush=True)
    print("PASS: transport kernel only; distributed dtype threshold and full model still require canary.")
if __name__=="__main__":
    main()
