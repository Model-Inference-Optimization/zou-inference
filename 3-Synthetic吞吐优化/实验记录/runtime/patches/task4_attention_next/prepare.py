"""Materialize a private header tree using stdlib only; never loads a device."""
from pathlib import Path
import hashlib, json
ROOT = Path(__file__).resolve().parent
UPSTREAM = Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/flashinfer')
HEADER_REL = 'data/include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh'
EXPECTED_HEADER_SHA256 = 'ed1d65fc8f1be7b22503709784d6f87eb691340f1a9392071a31ce488fabe771'
OLD = """          atomicMax(
              reinterpret_cast<int*>(&sm.w_head_sc_all()[g * SMG::WSC_GRP_STRIDE + vc * HPB + gid]),
              __float_as_int(fmaxf(ws00, ws01)));
          atomicMax(reinterpret_cast<int*>(
                        &sm.w_head_sc_all()[g * SMG::WSC_GRP_STRIDE + vc * HPB + gid + 8]),
                    __float_as_int(fmaxf(ws10, ws11)));"""
NEW = """          if constexpr (MT == ModelType::DSV4 && NUM_HEADS == 64 &&
                        QkMode == QkComputeMode::BF16 && MG_N_HG == 2 && DUAL_CACHE) {
            // TASK4_WSC_SUBGROUP_MAX_V1: four lanes share each scale address.
            // Reduce the SAME signed-bit values as atomicMax, including edge
            // bit patterns. Full-warp XOR1/XOR2 keeps disjoint 4-lane groups;
            // the whole math warp executes both shuffles uniformly.
            int max0 = __float_as_int(fmaxf(ws00, ws01));
            int max1 = __float_as_int(fmaxf(ws10, ws11));
            int peer0 = __shfl_xor_sync(0xffffffff, max0, 1);
            int peer1 = __shfl_xor_sync(0xffffffff, max1, 1);
            max0 = max0 > peer0 ? max0 : peer0;
            max1 = max1 > peer1 ? max1 : peer1;
            peer0 = __shfl_xor_sync(0xffffffff, max0, 2);
            peer1 = __shfl_xor_sync(0xffffffff, max1, 2);
            max0 = max0 > peer0 ? max0 : peer0;
            max1 = max1 > peer1 ? max1 : peer1;
            if (tid == 0) {
              atomicMax(reinterpret_cast<int*>(
                            &sm.w_head_sc_all()[g * SMG::WSC_GRP_STRIDE + vc * HPB + gid]), max0);
              atomicMax(reinterpret_cast<int*>(
                            &sm.w_head_sc_all()[g * SMG::WSC_GRP_STRIDE + vc * HPB + gid + 8]), max1);
            }
          } else {
            atomicMax(
                reinterpret_cast<int*>(&sm.w_head_sc_all()[g * SMG::WSC_GRP_STRIDE + vc * HPB + gid]),
                __float_as_int(fmaxf(ws00, ws01)));
            atomicMax(reinterpret_cast<int*>(
                          &sm.w_head_sc_all()[g * SMG::WSC_GRP_STRIDE + vc * HPB + gid + 8]),
                      __float_as_int(fmaxf(ws10, ws11)));
          }"""
def digest(raw): return hashlib.sha256(raw).hexdigest()
def write_new_or_equal(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw: raise RuntimeError('Refusing different file: '+str(path))
    else: path.write_bytes(raw)
def prepare():
    if digest((UPSTREAM/HEADER_REL).read_bytes()) != EXPECTED_HEADER_SHA256:
        raise RuntimeError('Pinned upstream MG source changed')
    upstream, candidate = {}, {}
    for p in sorted((UPSTREAM/'data/include/flashinfer/attention/sparse_mla_sm120').rglob('*')):
        if not p.is_file(): continue
        rel=p.relative_to(UPSTREAM).as_posix()
        raw=p.read_bytes(); upstream[rel]=digest(raw)
        if rel==HEADER_REL:
            src=raw.decode()
            if src.count(OLD)!=1:raise RuntimeError('Scale-atomic anchor drift')
            raw=src.replace(OLD,NEW,1).encode()
        out=ROOT/'include'/p.relative_to(UPSTREAM/'data/include')
        write_new_or_equal(out,raw);candidate[out.relative_to(ROOT).as_posix()]=digest(raw)
    rel='data/csrc/sparse_mla_sm120/prefill_dispatch.cu'
    raw=(UPSTREAM/rel).read_bytes();upstream[rel]=digest(raw)
    anchor='#include <flashinfer/attention/sparse_mla_sm120/execution/prefill_launch.cuh>'
    src=raw.decode()
    if src.count(anchor)!=1:raise RuntimeError('Dispatcher include drift')
    raw=src.replace(anchor,'#include "'+str(ROOT/'include/flashinfer/attention/sparse_mla_sm120/execution/prefill_launch.cuh')+'"',1).encode()
    out=ROOT/'csrc/prefill_dispatch.cu';write_new_or_equal(out,raw)
    candidate[out.relative_to(ROOT).as_posix()]=digest(raw)
    for p in sorted((UPSTREAM/'data/csrc/sparse_mla_sm120').glob('*')):
        if p.is_file():upstream[p.relative_to(UPSTREAM).as_posix()]=digest(p.read_bytes())
    for rel in ['jit/mla.py','mla/_sparse_mla_sm120/_execution.py']:
        upstream[rel]=digest((UPSTREAM/rel).read_bytes())
    key=digest(json.dumps(candidate,sort_keys=True).encode())[:16]
    m={'schema':1,'candidate':'task4_attention_next','variant':'signed_shuffle_subgroup_max_v1',
       'upstream':str(UPSTREAM),'upstream_sha256':upstream,'candidate_sha256':candidate,
       'module_name':'task4_sparse_mla_sm120_subgroup_max_'+key,
       'activation':'explicit_factory_only','activated':False,'GPU_validated':False,
       'scope':'DSV4/H64/BF16-QK/MG2/dual cache; masked and fulltile',
       'change':'Four-lane signed-bit shuffle max before one shared atomicMax; same maxima and barriers'}
    write_new_or_equal(ROOT/'manifest.json',(json.dumps(m,indent=2)+'\n').encode())
    return m
if __name__=='__main__':
    m=prepare();print(json.dumps({k:m[k] for k in ['candidate','variant','module_name','activated','GPU_validated','scope']},indent=2))
