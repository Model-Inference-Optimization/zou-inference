"""Compile source without loading CUDA library or creating GPU contexts."""
import datetime,hashlib,json,pathlib,subprocess,sys
ROOT=pathlib.Path("/home/zoujiarui/aiinfra/task4");PACKAGE=pathlib.Path(__file__).parent
SITE=pathlib.Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages")
NVCC=SITE/"nvidia/cu13/bin/nvcc"
OUT=PACKAGE/"build";OUT.mkdir(exist_ok=True)
cmd=[str(NVCC),"-std=c++17","-O3","-shared","--cudart=shared","-L"+str(PACKAGE/"build/link"),"-Xlinker=-rpath="+str(SITE/"nvidia/cu13/lib"),"-Xcompiler=-fPIC","--generate-code=arch=compute_120,code=sm_120","-I"+str(SITE/"torch/include"),"-I"+str(PACKAGE/"csrc"),str(PACKAGE/"native_inplace.cu"),"-o",str(OUT/"libtask4_qnorm_native.so")]
started=datetime.datetime.now(datetime.timezone.utc).isoformat();result=subprocess.run(cmd,capture_output=True,text=True)
(OUT/"compile.stdout").write_text(result.stdout);(OUT/"compile.stderr").write_text(result.stderr)
evidence=dict(started_utc=started,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=cmd,returncode=result.returncode,GPU_used=False,CUDA_library_loaded=False,source_sha256=hashlib.sha256((PACKAGE/"native_inplace.cu").read_bytes()).hexdigest(),numerical_qualified=False,performance_claim=None)
if result.returncode==0:evidence["library_sha256"]=hashlib.sha256((OUT/"libtask4_qnorm_native.so").read_bytes()).hexdigest()
(OUT/"compile-evidence.json").write_text(json.dumps(evidence,indent=2)+"\n");print(json.dumps(evidence,indent=2));print(result.stderr[-4500:]);raise SystemExit(result.returncode)
