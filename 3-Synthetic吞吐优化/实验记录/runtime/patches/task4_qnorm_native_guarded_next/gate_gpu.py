"""Default stdlib plan only; explicit GPU gate after formal service release."""
import argparse,hashlib,json,pathlib,sys,os
ROOT=pathlib.Path("/home/zoujiarui/aiinfra/task4");PACKAGE=pathlib.Path(__file__).parent
SHAPES=[0,1,17,128,160,511,1023,1024,1137,4220,4288,8056,8192,8576]
def plan():
 manifest=json.loads((PACKAGE/"manifest.json").read_text());paths=[pathlib.Path(path) for path in manifest["sources"]]+[PACKAGE/"manifest.json",ROOT/"runtime/patches/task4_qnorm_inplace_20261121/gate_gpu.py",pathlib.Path(__file__)]
 return dict(physical_gpu=4,shapes=SHAPES,sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},GPU_executed=False,numeric_requirement="Q and KV bitwise equality against installed original allocating op",mandatory=["warp/reduced-grid boundary1023/1024","negative/shortslotmapping","longpositions","sameQstorage","zero input no launch","twostream isolation","graph fallback changedinputs","allocation reduction"],model_qualified=False,formal_performance_claim=None)
def execute(args):
 if os.environ.get("CUDA_VISIBLE_DEVICES")!="4":raise RuntimeError("PhysicalGPU4only")
 if not args.output or not args.output.resolve().is_relative_to(ROOT/"results") or args.output.exists():raise ValueError("Fresh task4/results evidence required")
 args.output.mkdir(parents=True);proof=plan();(args.output/"plan.json").write_text(json.dumps(proof,indent=2)+"\n");sys.path.insert(0,str(ROOT/"runtime/patches"))
 import torch
 import vllm._custom_ops
 from task4_qnorm_native_guarded_next.integration import apply
 from workspace_reuse_20261114.verify_qnorm_candidate import phase_cache
 torch.cuda.set_device(0);torch.manual_seed(20261122);native=torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert;phase=phase_cache(327680,"cuda");cases=[]
 for n in SHAPES:
  for short in [False,True]:
   q=torch.randn(n,64,512,device="cuda",dtype=torch.bfloat16);kv=torch.randn(n,512,device="cuda",dtype=q.dtype);pos=(torch.arange(n,device="cuda",dtype=torch.int64)*31+260000)%327680;slots=torch.arange(max(0,n-3) if short else n,device="cuda",dtype=torch.int64);slots[::17]=-1
   cache=torch.full(((n+255)//256+1,256*584),90,device="cuda",dtype=torch.uint8);copy=cache.clone();work=q.clone();kv_before=kv.clone();ptr=work.data_ptr()
   if n:
    ref=native(q,kv,cache,slots,pos,phase,64,1e-6,256);got=apply(work,kv,copy,slots,pos,phase,1e-6,256);torch.cuda.synchronize();torch.testing.assert_close(got,ref,atol=0,rtol=0);assert torch.equal(cache,copy) and got.data_ptr()==ptr and torch.equal(kv,kv_before)
   else:
    got=apply(work,kv,copy,slots,pos,phase,1e-6,256);assert got.shape==q.shape
   cases.append(dict(rows=n,short_slots=short,Q_bitwise_equal=True,KV_bitwise_equal=True,output_alias=True));print(json.dumps(cases[-1]),flush=True)
   del q,kv,pos,slots,cache,copy,work,kv_before,got
   if n:del ref
 source=ROOT/"runtime/patches/task4_qnorm_inplace_20261121/gate_gpu.py";code=source.read_text().replace("task4_qnorm_inplace_20261121.integration","task4_qnorm_native_guarded_next.integration").replace('Path(__file__).parent/"integration.py"','ROOT/"runtime/patches/task4_qnorm_native_guarded_next/integration.py"').replace("atol=0.015625,rtol=0.0078125","atol=0,rtol=0")
 code=code.replace("install();fake=", "install(operator_probe=True);fake=");os.environ["TASK4_NATIVE_QNORM_GUARDED_INSTALL"]="1"
 ns=dict(__name__="native_research_gate",__file__=str(source));exec(compile(code,str(source),"exec"),ns);prior=sys.argv;sys.argv=[str(source),str(args.output/"stream-graph-allocation.json")]
 try:ns["main"]()
 finally:sys.argv=prior
 result=dict(passed=True,cases=cases,plan=proof,stream_graph_allocation=str(args.output/"stream-graph-allocation.json"),stream_graph_allocation_sha256=hashlib.sha256((args.output/"stream-graph-allocation.json").read_bytes()).hexdigest(),GPU_executed=True,model_qualified=False,formal_performance_claim=None)
 (args.output/"gate.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result),flush=True)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--execute",action="store_true");p.add_argument("--output",type=pathlib.Path);args=p.parse_args()
 if not args.execute:
  proof=plan();assert "torch" not in sys.modules;print(json.dumps(proof,indent=2));return
 execute(args)
if __name__=="__main__":main()
