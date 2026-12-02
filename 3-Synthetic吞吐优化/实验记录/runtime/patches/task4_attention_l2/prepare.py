"""Prepare a task4-owned CUDA header/source tree. CPU only."""
from pathlib import Path
import hashlib, json
ROOT = Path(__file__).resolve().parent
UPSTREAM = Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/flashinfer')
HEADER_REL = 'data/include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh'
OLD = '    const uint64_t kv_l2_policy = create_l2_evict_first_policy();'
NEW = """    // Task4 candidate: H32 CTAs and neighbouring SWA queries reuse KV.
    // Cache eviction priority only; arithmetic, indices and sync are unchanged.
    const uint64_t kv_l2_policy =
        (MT == ModelType::DSV4 && NUM_HEADS == 64)
            ? create_l2_evict_last_policy()
            : create_l2_evict_first_policy();"""
def digest(data): return hashlib.sha256(data).hexdigest()
def write_new_or_equal(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data: raise RuntimeError('Refusing different file: '+str(path))
    else: path.write_bytes(data)
def prepare():
    source_root = UPSTREAM/'data/include/flashinfer/attention/sparse_mla_sm120'
    copied, upstream = {}, {}
    for p in sorted(source_root.rglob('*')):
        if not p.is_file(): continue
        rel = p.relative_to(UPSTREAM).as_posix()
        raw = p.read_bytes(); upstream[rel] = digest(raw)
        if rel == HEADER_REL:
            text = raw.decode()
            if text.count(OLD) != 1: raise RuntimeError('CUDA source anchor drift')
            raw = text.replace(OLD, NEW, 1).encode()
        target = ROOT/'include'/p.relative_to(UPSTREAM/'data/include')
        write_new_or_equal(target,raw)
        copied[target.relative_to(ROOT).as_posix()] = digest(raw)
    rel='data/csrc/sparse_mla_sm120/prefill_dispatch.cu'
    raw=(UPSTREAM/rel).read_bytes(); upstream[rel]=digest(raw)
    target_header=ROOT/'include/flashinfer/attention/sparse_mla_sm120/execution/prefill_launch.cuh'
    anchor='#include <flashinfer/attention/sparse_mla_sm120/execution/prefill_launch.cuh>'
    text=raw.decode()
    if text.count(anchor)!=1: raise RuntimeError('Dispatcher include anchor drift')
    raw=text.replace(anchor,'#include "'+str(target_header)+'"',1).encode()
    target=ROOT/'csrc/prefill_dispatch.cu';write_new_or_equal(target,raw)
    copied[target.relative_to(ROOT).as_posix()]=digest(raw)
    for p in sorted((UPSTREAM/'data/csrc/sparse_mla_sm120').glob('*')):
        if p.is_file():upstream[p.relative_to(UPSTREAM).as_posix()]=digest(p.read_bytes())
    for rel in ['jit/mla.py','mla/_sparse_mla_sm120/_execution.py']:
        upstream[rel]=digest((UPSTREAM/rel).read_bytes())
    key=digest(json.dumps(copied,sort_keys=True).encode())[:16]
    manifest={'schema':1,'candidate':'task4_attention_l2','upstream':str(UPSTREAM),
        'upstream_sha256':upstream,'candidate_sha256':copied,
        'module_name':'task4_sparse_mla_sm120_l2_'+key,
        'activated':False,'GPU_validated':False,
        'change':'Only DSV4/H64 MG prefill KV eviction priority evict_first to evict_last'}
    write_new_or_equal(ROOT/'manifest.json',(json.dumps(manifest,indent=2)+'\n').encode())
    return manifest
if __name__=='__main__':
    m=prepare(); print(json.dumps({k:m[k] for k in ['candidate','module_name','activated','GPU_validated','change']},indent=2))
