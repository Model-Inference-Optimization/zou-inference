"""Explicit GPU gate, plan-only by default. Never installs into existing service."""
import argparse,hashlib,json,pathlib,sys,os
ROOT=pathlib.Path("/home/zoujiarui/aiinfra/task4")
SHAPES=[0,1,17,128,160,1137,4220,4288,8056,8192,8576]
def plan():
    paths=[ROOT/"runtime/patches/task4_qnorm_inplace_next/integration.py",ROOT/"runtime/patches/workspace_reuse_20261114/qnorm_candidate.py",ROOT/"runtime/patches/task4_qnorm_inplace_20261121/gate_gpu.py",pathlib.Path(__file__),pathlib.Path(__file__).with_name("extension.py")]
    return dict(classification="GPU qualification plan only",execute=False,physical_gpu=4,shapes=SHAPES,required=["native KV byte equality","BF16 Q tolerance and input alias","two disjoint streams","graph fallback with changed inputs","max-shape allocation delta","fixed N specialization across variable rows"],sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},model_qualified=False,formal_performance_claim=None)
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--execute",action="store_true");parser.add_argument("--output",type=pathlib.Path);args=parser.parse_args();p=plan()
    if not args.execute:
        assert "torch" not in sys.modules and "triton" not in sys.modules
        print(json.dumps(p,indent=2));return
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="4":raise RuntimeError("Set explicit physical GPU4 only")
    if not args.output or not args.output.resolve().is_relative_to(ROOT/"results"):raise RuntimeError("GPU evidence must use fresh task4/results path")
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    # Isolate compiled cache from the live service cache; inspect current GPU
    # handles and owned benchmark state before explicitly invoking this gate.
    os.environ["TRITON_CACHE_DIR"]=str(args.output/"triton-cache")
    sys.path.insert(0,str(ROOT/"runtime/patches"))
    import torch
    import vllm._custom_ops
    from task4_qnorm_inplace_next.integration import apply
    from workspace_reuse_20261114.verify_qnorm_candidate import phase_cache
    torch.cuda.set_device(0);torch.manual_seed(20261121);phase=phase_cache(327680,"cuda");native=torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
    cases=[]
    for n in SHAPES:
        q=torch.randn(n,64,512,device="cuda",dtype=torch.bfloat16);kv=torch.randn(n,512,device="cuda",dtype=q.dtype);kv_before=kv.clone();positions=(torch.arange(n,device="cuda",dtype=torch.int64)*31+259900)%327680;slots=torch.arange(max(0,n-3),device="cuda",dtype=torch.int64);slots[::17]=-1
        c1=torch.full(((n+255)//256+1,256*584),90,device="cuda",dtype=torch.uint8);c2=c1.clone()
        if n:
            ref=native(q,kv,c1,slots,positions,phase,64,1e-6,256);work=q.clone();ptr=work.data_ptr();got=apply(work,kv,c2,slots,positions,phase,1e-6,256);torch.cuda.synchronize();torch.testing.assert_close(got,ref,atol=0.015625,rtol=0.0078125);assert got.data_ptr()==ptr and torch.equal(c1,c2) and torch.equal(kv,kv_before)
            error=float((got.float()-ref.float()).abs().max())
        else:
            # Native empty-grid support is not assumed; apply must return empty
            # safely. It still calls native KV-only; catch a genuine zero-grid
            # rejection as gate failure rather than silently skipping it.
            got=apply(q,kv,c2,slots,positions,phase,1e-6,256);torch.cuda.synchronize();assert got.shape==q.shape;error=0
        cases.append(dict(rows=n,passed=True,max_abs=error));print(json.dumps(cases[-1]),flush=True)
        del q,kv,kv_before,c1,c2,positions,slots,got
        if n:del ref,work
    metas=[]
    for path in (args.output/"triton-cache").rglob("_qnorm_rope_out_kernel.json"):
        metas.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    assert len(metas)==1,("Unexpected redundant Qnorm specializations",len(metas))
    # Reuse the already established allocation/stream/graph gate on the exact
    # new integration by compiling a source-derived, pinned test variant.
    source=ROOT/"runtime/patches/task4_qnorm_inplace_20261121/gate_gpu.py"
    code=source.read_text().replace("task4_qnorm_inplace_20261121.integration","task4_qnorm_inplace_next.integration")
    code=code.replace('Path(__file__).parent/"integration.py"','ROOT/"runtime/patches/task4_qnorm_inplace_next/integration.py"')
    program=dict(__name__="constant_n_reuse_gate",__file__=str(source));exec(compile(code,str(source),"exec"),program)
    prior=sys.argv;sys.argv=[str(source),str(args.output/"stream-graph-allocation.json")]
    try:program["main"]()
    finally:sys.argv=prior
    result=dict(passed=True,plan=p,shape_cases=cases,variable_rows_qnorm_specializations=len(metas),metadata=metas,stream_graph_allocation=str(args.output/"stream-graph-allocation.json"),full_model_qualified=False,formal_performance_claim=None)
    (args.output/"gate.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result),flush=True)
if __name__=="__main__":main()
