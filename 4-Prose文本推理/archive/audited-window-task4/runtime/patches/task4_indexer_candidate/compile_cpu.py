"""Offline SM120a compilation only. No torch, CUDA context or kernel launch."""
from pathlib import Path
import json,os,subprocess,time,sys
root=Path(__file__).resolve().parent
m=json.loads((root/"manifest.json").read_text())
env=dict(os.environ,CUDA_VISIBLE_DEVICES="")
results=[]
for variant in (sys.argv[1:] or ("reference","kvreuse","fragpair")):
 cmd=["/usr/bin/nice","-n","15","/usr/local/cuda/bin/nvcc","-c",str(root/("compile_"+variant+".cu")),
      "-o",str(root/("compile_"+variant+".o")),"-std=c++17","--expt-relaxed-constexpr",
      "-O3","--threads=1","-gencode=arch=compute_120a,code=sm_120a",
      "-I"+m["upstream_include"],"-Xptxas=-v"]
 start=time.monotonic()
 r=subprocess.run(cmd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (root/("compile_"+variant+".log")).write_text(r.stdout)
 rec={"variant":variant,"seconds":time.monotonic()-start,"returncode":r.returncode,"command":cmd}
 results.append(rec)
 print(json.dumps(rec),flush=True);print(r.stdout[-5000:],flush=True)
(root/("compile-cpu-evidence"+"".join("-"+x for x in sys.argv[1:])+".json")).write_text(json.dumps({"results":results,"gpu_executed":False},indent=2)+"\n")
raise SystemExit(any(r["returncode"] for r in results))
