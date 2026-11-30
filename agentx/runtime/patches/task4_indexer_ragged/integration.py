"""Process-local SM120 dense-indexer fragment reuse; shared venv stays read-only."""
from pathlib import Path
import collections, ctypes, hashlib, json, os, sys
ROOT=Path(__file__).resolve().parent
_STATE=None
_WRAPPERS=[]

def source_evidence():
    m=json.loads((ROOT/'manifest.json').read_text())
    for path,key in [(Path(m['upstream_header']),'source_sha256'),(ROOT/'sm120_fp8_mqa_logits_kvreuse.cuh','candidate_sha256'),(ROOT/'sm120_fp8_mqa_logits_fragpair.cuh','fragpair_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=m[key]:
            raise RuntimeError('task4 indexer kernel source drift: '+str(path))
    for name,want in m['implementation_files'].items():
        if name=='integration.py':continue
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=want:raise RuntimeError('Ragged source drift: '+name)
    return {'upstream_sha256':m['source_sha256'],'fragpair_sha256':m['fragpair_sha256'],
            'library_sha256':hashlib.sha256((ROOT/'gpu_launcher.so').read_bytes()).hexdigest(),
            'integration_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'launcher_sha256':hashlib.sha256((ROOT/'gpu_launcher.cu').read_bytes()).hexdigest()}

def make_wrapper(original,variant=2,*,min_rows=0):
    import torch
    if variant not in (0,2):raise ValueError('Only reference/fragpair variants qualified')
    lib=ctypes.CDLL(str(ROOT/'gpu_launcher.so'))
    lib.task4_last_error.restype=ctypes.c_char_p
    lib.task4_launch.argtypes=[ctypes.c_void_p]*7+[ctypes.c_uint32]*5+[ctypes.c_int,ctypes.c_uint64]
    lib.task4_launch.restype=ctypes.c_int
    stats={'calls':0,'fast_calls':0,'fallback':{},'shapes':[],'variant':variant,'min_rows':min_rows}
    device_ok={}
    def fallback(reason,args,dtype):
        stats['fallback'][reason]=stats['fallback'].get(reason,0)+1
        return original(*args,logits_dtype=dtype)
    def wrapper(q,kv,weights,starts,ends,max_seqlen_k,logits_dtype=torch.float32):
        args=(q,kv,weights,starts,ends,max_seqlen_k)
        stats['calls']+=1
        if logits_dtype!=torch.float32:return fallback('logits_dtype',args,logits_dtype)
        if not isinstance(q,(tuple,list))or len(q)!=2 or q[1] is not None:return fallback('q_scale',args,logits_dtype)
        if not isinstance(kv,(tuple,list))or len(kv)!=2:return fallback('kv_tuple',args,logits_dtype)
        qv=q[0];kvv,scales=kv
        tensors=[qv,kvv,scales,weights,starts,ends]
        if not all(isinstance(t,torch.Tensor)and t.is_cuda for t in tensors):return fallback('device',args,logits_dtype)
        if any(t.device!=qv.device for t in tensors):return fallback('device_mismatch',args,logits_dtype)
        if qv.device.index!=torch.cuda.current_device():return fallback('current_device',args,logits_dtype)
        if qv.dim()!=3 or tuple(qv.shape[1:])!=(64,128)or kvv.dim()!=2 or kvv.shape[1]!=128:return fallback('head_shape',args,logits_dtype)
        m,n=int(qv.shape[0]),int(kvv.shape[0]);width=int(max_seqlen_k)
        if m<min_rows:return fallback('small_rows',args,logits_dtype)
        if not m or not n or width<=0:return fallback('shape',args,logits_dtype)
        if qv.dtype!=torch.float8_e4m3fn or kvv.dtype!=torch.float8_e4m3fn:return fallback('qkv_dtype',args,logits_dtype)
        if scales.dtype!=torch.float32 or weights.dtype!=torch.float32 or starts.dtype!=torch.int32 or ends.dtype!=torch.int32:return fallback('aux_dtype',args,logits_dtype)
        if tuple(scales.shape)!=(n,)or tuple(weights.shape)!=(m,64)or tuple(starts.shape)!=(m,)or tuple(ends.shape)!=(m,):return fallback('aux_shape',args,logits_dtype)
        if not all(t.is_contiguous()for t in tensors):return fallback('noncontiguous',args,logits_dtype)
        if any(t.data_ptr()%16 for t in tensors[:4]):return fallback('TMA_alignment',args,logits_dtype)
        device=qv.device.index
        if device not in device_ok:
            prop=torch.cuda.get_device_properties(device)
            device_ok[device]=(prop.major,prop.minor,prop.multi_processor_count)==(12,0,188)
        if not device_ok[device]:return fallback('architecture',args,logits_dtype)
        stride=(width+255)//256*256;padded=(m+1)//2*2
        if padded*stride*4>256*1024*1024:return fallback('cap256',args,logits_dtype)
        # Partition disjoint KV intervals when Q alone cannot fill the 188 SMs.
        # No reduction or change of arithmetic order is introduced by this split.
        splits=min(max(1,(188+(m+1)//2-1)//((m+1)//2)),max(1,(n+127)//128))
        storage=torch.empty((padded,stride),device=qv.device,dtype=torch.float32)
        out=storage[:m,:width]
        e=lib.task4_launch(*[t.data_ptr()for t in tensors+[out]],m,n,width,stride,splits,variant,torch.cuda.current_stream(device).cuda_stream)
        if e:raise RuntimeError('task4 dense indexer launch failed: '+lib.task4_last_error().decode())
        stats['fast_calls']+=1
        mods=stats.setdefault('n_mod4',{});mods[str(n%4)]=mods.get(str(n%4),0)+1
        sample=[m,n,width,stride,splits]
        if sample not in stats['shapes']and len(stats['shapes'])<16:stats['shapes'].append(sample)
        return out
    wrapper._task4_stats=stats
    wrapper._task4_indexer_ragged=True
    wrapper._task4_original=original
    _WRAPPERS.append(wrapper)
    return wrapper

def get_stats():return [dict(w._task4_stats)for w in _WRAPPERS]

def install():
    global _STATE
    if _STATE is not None:return dict(_STATE)
    if os.environ.get('TASK4_INDEXER_RAGGED')!='1':raise RuntimeError('Explicit fragpair opt-in required')
    evidence=source_evidence()
    from vllm.model_executor.layers import sparse_attn_indexer as sparse
    old=sparse.fp8_fp4_mqa_logits
    if getattr(old,'_task4_indexer_ragged',False):raise RuntimeError('Unexpected previous fragpair wrapper')
    wrapped=make_wrapper(old,variant=2,min_rows=int(os.environ.get('TASK4_INDEXER_RAGGED_MIN_ROWS','376')))
    sparse.fp8_fp4_mqa_logits=wrapped
    _STATE={'active':True,'module':sparse.__name__,'evidence':evidence,'generation':os.environ.get('TASK4_LAUNCH_GENERATION'),'min_rows':wrapped._task4_stats['min_rows']}
    return dict(_STATE)
