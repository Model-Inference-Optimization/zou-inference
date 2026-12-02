"""Compile two targeted kernels with CUDA hidden. No launch or module load."""
from pathlib import Path
import json, os, subprocess, time
r=Path(__file__).resolve().parent
up=Path(json.loads((r/'manifest.json').read_text())['upstream'])
env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
cmd=['/usr/local/cuda/bin/nvcc','-c',str(r/'compile_probe.cu'),'-o',str(r/'compile_probe.o'),
    '-std=c++17','--expt-relaxed-constexpr','-O3','--threads=1','-use_fast_math','-gencode=arch=compute_120a,code=sm_120a',
    '-I'+str(up/'data/cccl/cub'),'-I'+str(up/'data/cccl/libcudacxx/include'),'-I'+str(up/'data/cccl/thrust'),'-I'+str(r/'include'),'-I'+str(up/'data/include'),'-I'+str(up/'data/csrc'),
    '-Xptxas=-v']
start=time.monotonic()
p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
(r/'compile-cpu.log').write_text(p.stdout)
result={'returncode':p.returncode,'seconds':time.monotonic()-start,'command':cmd,
    'CUDA_VISIBLE_DEVICES':'','GPU_launched':False}
(r/'compile-cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2));print(p.stdout[-8000:])
raise SystemExit(p.returncode)
