"""Offline nvcc and disassembly only; CUDA_VISIBLE_DEVICES empty, no device load."""
from pathlib import Path
import hashlib, json, os, re, subprocess, time
ROOT=Path(__file__).resolve().parent
m=json.loads((ROOT/'manifest.json').read_text());up=Path(m['upstream'])
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
probe=(ROOT/'compile_probe.cu').read_text()
ref=probe.replace('"include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh"',
 '"'+str(ROOT.parent/'task4_attention_second/include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh')+'"')
(ROOT/'reference_probe.cu').write_text(ref)
common=['-std=c++17','--expt-relaxed-constexpr','-O3','--threads=1','-use_fast_math',
 '-gencode=arch=compute_120a,code=sm_120a',
 '-I'+str(up/'data/cccl/cub'),'-I'+str(up/'data/cccl/libcudacxx/include'),'-I'+str(up/'data/cccl/thrust'),
 '-I'+str(up/'data/include'),'-I'+str(up/'data/csrc'),'-Xptxas=-v']
rows=[]
for label,source in [('reference','reference_probe.cu'),('candidate','compile_probe.cu')]:
 output=ROOT/(label+'.cubin')
 cmd=['/usr/local/cuda/bin/nvcc','-cubin',str(ROOT/source),'-o',str(output),*common]
 start=time.monotonic();p=subprocess.run(cmd,env=env,capture_output=True,text=True)
 log=p.stdout+p.stderr;(ROOT/(label+'-compile.log')).write_text(log)
 item=dict(label=label,returncode=p.returncode,seconds=time.monotonic()-start,command=cmd)
 if p.returncode==0:
  dis=subprocess.run(['/usr/local/cuda/bin/cuobjdump','--dump-sass',str(output)],env=env,capture_output=True,text=True)
  (ROOT/(label+'.sass')).write_text(dis.stdout+dis.stderr)
  item.update(cubin_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
    disassembly_returncode=dis.returncode)
  functions=[]
  for block in re.split(r'Function : ',dis.stdout)[1:]:
   symbol=block.splitlines()[0].strip()
   functions.append(dict(symbol=symbol,redux_count=len(re.findall(r'REDUX',block)),
     shared_atomic_count=len(re.findall(r'ATOMS',block)),
     shuffle_count=len(re.findall(r'SHFL',block)),
     warp_mask_match_count=len(re.findall(r'MATCH',block))))
  item['functions']=functions
 rows.append(item)
 if p.returncode:print(log[-5000:]);break
result=dict(status='offline_compiled' if len(rows)==2 and all(x['returncode']==0 and x.get('disassembly_returncode')==0 for x in rows) else 'failed',
 CUDA_VISIBLE_DEVICES='',GPU_launched=False,GPU_module_loaded=False,service_activated=False,rows=rows)
(ROOT/'compile-cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
raise SystemExit(0 if result['status']=='offline_compiled' else 1)
