"""Root-only numerical-sensitivity probe; not model acceptance or a speed gate."""
from pathlib import Path
import argparse,ctypes,hashlib,importlib.util,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parent;TASK4=ROOT.parents[2]

def main():
 p=argparse.ArgumentParser();p.add_argument("--execute",action="store_true");p.add_argument("--gpu",type=int,choices=range(4,8),default=4);p.add_argument("--rows",type=int,default=17);p.add_argument("--keys",type=int,default=8195);p.add_argument("--output",type=Path);a=p.parse_args()
 if not a.execute:print(json.dumps(dict(status="prepared_not_executed",GPU=False,rows=a.rows,keys=a.keys,purpose="actual selector ordering -> deployed attention numerical sensitivity")));return
 if os.environ.get("CUDA_VISIBLE_DEVICES")!=str(a.gpu):raise RuntimeError("matching allowed singleGPU required")
 if not a.output or a.output.exists()or not a.output.resolve().is_relative_to(TASK4/"results"):raise RuntimeError("fresh task4/results path required")
 if subprocess.check_output(["nvidia-smi","-i","4,5,6,7","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip():raise RuntimeError("allocation busy; no service signalled")
 if a.rows<5 or a.keys<1024:raise ValueError("rows>=5,keys>=1024")
 manifest=json.loads((ROOT/"manifest.json").read_text())
 for name,want in manifest["sources"].items():
  if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=want:raise RuntimeError("source drift: "+name)
 a.output.mkdir();sys.path.insert(0,str(ROOT.parent));os.environ["TASK4_RUNTIME"]="0"
 for env,tail in[("XDG_CACHE_HOME","xdg"),("FLASHINFER_WORKSPACE_BASE","flashinfer"),("TMPDIR","tmp"),("TORCH_EXTENSIONS_DIR","torch"),("CUDA_CACHE_PATH","cuda")]:
  d=TASK4/"runtime/cache/indexer-attention-quality"/tail;d.mkdir(parents=True,exist_ok=True);os.environ[env]=str(d)
 os.environ["FLASHINFER_CUDA_ARCH_LIST"]="12.0a";os.environ["FLASHINFER_NVCC_THREADS"]="1";os.environ["MAX_JOBS"]="2"
 os.environ["PATH"]=str(Path(sys.executable).parent)+os.pathsep+os.environ["PATH"]
 import torch
 from vllm import _custom_ops as ops
 from vllm.utils.deep_gemm import fp8_fp4_mqa_logits
 from task4_indexer_ragged.integration import make_wrapper
 from task4_indexer_streaming_v3.api import Workspace
 from task4_attention_second.integration import verify_sources,make_factory
 from flashinfer.jit.mla import gen_sparse_mla_sm120_module
 spec=importlib.util.spec_from_file_location("task4_attention_quality_helpers",ROOT.parent/"task4_attention_second/gate_gpu.py");helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers);helpers.torch=torch
 attention_manifest=verify_sources();upstream=gen_sparse_mla_sm120_module();attention=make_factory(lambda:upstream,attention_manifest)().build_and_load()
 torch.manual_seed(731);m,n=a.rows,a.keys
 iq=torch.randn(m,64,128,device="cuda").mul_(.3).to(torch.float8_e4m3fn);ik=torch.randn(n,128,device="cuda").mul_(.3).to(torch.float8_e4m3fn)
 weights=torch.randn(m,64,device="cuda").mul_(.1);scales=torch.ones(n,device="cuda")
 starts=torch.tensor([0 if i%2==0 else n//3 for i in range(m)],device="cuda",dtype=torch.int32);ends=torch.full_like(starts,n);lengths=ends-starts;zero=torch.zeros_like(starts)
 dense=make_wrapper(fp8_fp4_mqa_logits,variant=2,min_rows=0)((iq,None),(ik,scales),weights,starts,ends,n,logits_dtype=torch.float32)
 r1=torch.empty((m,512),device="cuda",dtype=torch.int32);r2=torch.empty_like(r1)
 def select(out):ops.top_k_per_row_prefill(dense,zero,lengths,out,m,dense.stride(0),1,512)
 select(r1);select(r2);ws=Workspace(m,n,device="cuda:0");candidate=ws.run(iq,ik,scales,weights,starts,ends,n).clone();torch.cuda.synchronize()
 if bool(ws.status.any()):raise RuntimeError("streaming candidate status nonzero")
 attnq=torch.randn(m,64,512,device="cuda",dtype=torch.bfloat16)*.3
 main=helpers.pack_cache(1,256,1181);extra=helpers.pack_cache((n+63)//64,64,8181)
 mainidx=torch.full((m,128),-1,device="cuda",dtype=torch.int32);sink=torch.linspace(-2.,3.,64,device="cuda")
 guarded=[];outputs={};lses={};indices={}
 for name,relative in[("reference_first",r1),("reference_repeat",r2),("candidate_v3",candidate),("reference_sorted",r1.sort(1).values)]:
  idx=torch.where(relative>=0,relative+starts[:,None],-1).contiguous();indices[name]=idx
  guard=torch.full((m+4,64,512),-99.,device="cuda",dtype=torch.bfloat16);lguard=torch.full((m+4,64),-77.,device="cuda");out=guard[2:-2];lse=lguard[2:-2]
  attention.sparse_mla_sm120_paged_attention(attnq,main,mainidx,out,lse,512**-.5,1,3,None,sink,extra,idx,None,False)
  guarded.append((guard,lguard));outputs[name]=out;lses[name]=lse
 torch.cuda.synchronize()
 def comparison(name):
  ref=outputs["reference_first"].float();cur=outputs[name].float();d=cur-ref;absd=d.abs().flatten();den=ref.square().sum().sqrt().clamp_min(1e-20)
  dot=(ref*cur).sum(-1);cos=dot/(ref.square().sum(-1).sqrt()*cur.square().sum(-1).sqrt()).clamp_min(1e-20)
  return dict(output_bytes_equal=bool(torch.equal(outputs["reference_first"].view(torch.uint8),outputs[name].view(torch.uint8))),lse_bytes_equal=bool(torch.equal(lses["reference_first"].view(torch.uint8),lses[name].view(torch.uint8))),max_abs=float(absd.max()),mean_abs=float(absd.mean()),p99_abs=float(absd.quantile(.99)),relative_l2=float(d.square().sum().sqrt()/den),cosine_mean=float(cos.mean()),cosine_min=float(cos.min()),selected_set_equal=bool(torch.equal(indices["reference_first"].sort().values,indices[name].sort().values)),selected_order_equal=bool(torch.equal(indices["reference_first"],indices[name])))
 guards=all(bool((x[:2]==-99).all()and(x[-2:]==-99).all()and(l[:2]==-77).all()and(l[-2:]==-77).all())for x,l in guarded)
 result=dict(status="numeric_sensitivity_probe_complete",GPU_used=True,gpu=a.gpu,rows=m,keys=n,attention="frozen task4_attention_second deployed nativePV MG_DUAL fulltile",source_manifest_sha256=hashlib.sha256((ROOT/"manifest.json").read_bytes()).hexdigest(),guards=guards,finite_outputs=all(bool(torch.isfinite(x).all())for x in outputs.values()),comparisons={name:comparison(name)for name in["reference_repeat","candidate_v3","reference_sorted"]},quality_acceptance=False,limitations=["synthetic score and attention Q/KV are independent; this is numerical sensitivity only","equal membership can change per64 FP8-weight quantization; actual whole-model task quality still required","reference_repeat records nondeterminism; not an acceptance tolerance","no speed or official benchmark claim"])
 (a.output/"summary.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result))
if __name__=="__main__":main()
