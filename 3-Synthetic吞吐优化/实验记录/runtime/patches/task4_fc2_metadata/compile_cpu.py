"""Offline SM120 CuTe A/B compile with explicit CUDA traps; no launch/JIT engine."""
from pathlib import Path
from collections import Counter
import hashlib,json,os,re,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
for key,value in dict(CUDA_VISIBLE_DEVICES='',TASK4_RUNTIME='0',CUTE_DSL_ARCH='sm_120a',CUTE_DSL_KEEP='ptx,cubin',CUTE_DSL_DUMP_DIR=str(ROOT/'artifacts'),CUTE_DSL_CACHE_DIR=str(ROOT/'cache/cute'),B12X_COMPILE_CACHE_DIR=str(ROOT/'cache/b12x'),TMPDIR=str(ROOT/'cache/tmp'),PYTHONDONTWRITEBYTECODE='1').items():os.environ[key]=value
for name in ['artifacts','cache/cute','cache/b12x','cache/tmp']:(ROOT/name).mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT.parent))
import cuda.bindings.driver as cuda
attempts=[]
def forbidden(*args,**kwargs):
 attempts.append('cuInit');raise RuntimeError('Offline compile forbids CUDA initialization')
cuda.cuInit=forbidden
import torch
for name in ['_lazy_init','init','current_device','get_device_properties','get_device_capability','set_device','is_available','device_count','synchronize']:
 def trap(*args,_name=name,**kwargs):
  attempts.append('torch.cuda.'+_name);raise RuntimeError('Offline compile forbids '+_name)
 setattr(torch.cuda,name,trap)
import cutlass,cutlass.cute as cute
from cutlass.base_dsl.compiler import CompileCallable,OptLevel
from cutlass.base_dsl.runtime import cuda as cuda_helpers
attribute_reads=[]
max_smem_attr=cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR
def offline_attribute(attr,*args,**kwargs):
 if attr!=max_smem_attr:raise RuntimeError('Unpinned architecture attribute '+str(attr))
 attribute_reads.append(str(attr));return 131072
cuda_helpers.get_device_attribute=offline_attribute
# Imports of CUDA binding extensions require their type objects, so trap only
# driver functions (uppercase operation after cu), never cuuint32_t/CUstream.
for name in dir(cuda):
 if re.match(r'^cu[A-Z]',name)and callable(getattr(cuda,name))and not isinstance(getattr(cuda,name),type):
  def driver_trap(*args,_name=name,**kwargs):
   attempts.append(_name);raise RuntimeError('Offline compile forbids driver '+_name)
  setattr(cuda,name,driver_trap)
from b12x._lib.utils import make_ptr
from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel as Reference
from task4_fc2_metadata.candidate import W4A8MaterializedPhase2Kernel as Candidate
from task4_fc2_metadata.gate_launch import Launch
compiler=CompileCallable(OptLevel(2))
rows=[]
for label,cls in [('reference',Reference),('candidate',Candidate)]:
 for source_m in [16,64,128]:
  for deterministic,per_expert in [(d,g)for d in [True,False]for g in [False,True]]:
   tag=f'{label}-m{source_m}-'+('store'if deterministic else'atomic')+('-expert'if per_expert else'-scalar')
   outdir=ROOT/'artifacts'/tag;outdir.mkdir(exist_ok=True)
   def fake(dtype):return make_ptr(dtype,16,cute.AddressSpace.gmem,assumed_align=16)
   types=[cutlass.Uint32,cutlass.Uint32,cutlass.Uint32,cutlass.BFloat16,cutlass.Int32,cutlass.Float32,cutlass.Int32,cutlass.Int32,cutlass.Int32,cutlass.Float32,cutlass.Float32,cutlass.Uint32]
   before={p:p.stat().st_mtime_ns for p in (ROOT/'artifacts').glob('*')if p.is_file()}
   kernel=cls(source_tile_m=source_m,deterministic_output=deterministic)
   start=time.monotonic()
   compiled=compiler(Launch(kernel,8,source_m,13,per_expert_global=per_expert),*[fake(d)for d in types],cutlass.Int32(188),cuda.CUstream(0),no_jit_engine=True)
   paths=[p for p in (ROOT/'artifacts').glob('*')if p.is_file()and p.stat().st_mtime_ns!=before.get(p)]
   record=dict(label=label,source_m=source_m,deterministic=deterministic,per_expert_global=per_expert,seconds=time.monotonic()-start,dynamic_shared_bytes=kernel.shared_bytes,artifacts=[])
   for path in sorted(paths):
    target=outdir/('kernel'+path.suffix);path.replace(target)
    entry=dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    if target.suffix=='.cubin':
     sass=subprocess.check_output(['/usr/local/cuda/bin/cuobjdump','--dump-sass',str(target)],text=True)
     resources=subprocess.check_output(['/usr/local/cuda/bin/cuobjdump','--dump-resource-usage',str(target)],text=True)
     target.with_suffix('.sass').write_text(sass);target.with_suffix('.resources.txt').write_text(resources)
     ops=re.findall(r'/\*[0-9a-f]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9.]+)',sass)
     entry.update(resources=resources,opcodes=dict(Counter(ops)),sass_instructions=len(ops))
    if target.suffix=='.ptx':
     ptx=target.read_text();assert '.reqntid 128, 1, 1'in ptx and '.minnctapersm 2'in ptx
     entry.update(mma_count=ptx.count('mma.sync.aligned.'),cp_async_count=ptx.count('cp.async.'),bar_sync_count=ptx.count('bar.sync'))
    record['artifacts'].append(entry)
   assert {x['path'].rsplit('.',1)[-1]for x in record['artifacts']}=={'ptx','cubin'},record
   rows.append(record);print(json.dumps({k:v for k,v in record.items()if k!='artifacts'}),flush=True)
assert not attempts
result=dict(status='offline_compiled',rows=rows,driver_calls_attempted=attempts,GPU_launched=False,architecture_metadata=dict(sm='sm_120a',max_shared_memory_per_multiprocessor=131072,attribute_reads=attribute_reads,source='https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy',quote='For devices of compute capability 12.0, shared memory capacity per SM is 128KB.'),launch_metadata=dict(min_blocks_per_mp=2,threads_per_cta=128,stages=2,grid='(1,1,max_active_clusters*2)',max_active_clusters=188),compile_options='OptLevel(2); no_jit_engine=True; identical baseline/candidate')
(ROOT/'compile-cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'status':result['status'],'count':len(rows),'driver_calls_attempted':attempts}))
