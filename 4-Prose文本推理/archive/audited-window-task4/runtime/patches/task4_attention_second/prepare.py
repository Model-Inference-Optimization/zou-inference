"""Private, inactive DSV4 native-transpose PV B candidate; stdlib preparation only."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
UPSTREAM=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/flashinfer')
MG='data/include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh'
WARP='data/include/flashinfer/attention/sparse_mla_sm120/compute/warp_tiles.cuh'
OLD_CALL='pv_fp8_d2_16x8_pair<KV::KV_SMEM_STRIDE, BI + 16, CT::XV_KSTEPS, USE_WFP8_ROW_XOR>('
NEW_CALL='''pv_fp8_d2_16x8_pair<KV::KV_SMEM_STRIDE, BI + 16, CT::XV_KSTEPS,
                    USE_WFP8_ROW_XOR,
                    (MT == ModelType::DSV4 && NUM_HEADS == 64 &&
                     QkMode == QkComputeMode::BF16 && DUAL_CACHE)>('''
OLD_TEMPLATE='template <int KV_STRIDE, int W_STRIDE, int KSTEPS, bool ROW_XOR>\n__device__ __forceinline__ void pv_fp8_d2_16x8_pair'
NEW_TEMPLATE='template <int KV_STRIDE, int W_STRIDE, int KSTEPS, bool ROW_XOR, bool TASK4_NATIVE_B = false>\n__device__ __forceinline__ void pv_fp8_d2_16x8_pair'
OLD_BODY='''    uint32_t b0, b1;
    d2_load_b_fp8<KV_STRIDE>(b0, b1, v, ks * 32, dim, lane);
    uint32_t a00, a01, a02, a03, a10, a11, a12, a13;'''
NEW_BODY='''    uint32_t b0, b1;
    if constexpr (TASK4_NATIVE_B) {
      // TASK4_NATIVE_PV_B_V1. Raw transposed-byte LDSM gives B packing:
      // v0/v2 bytes = entries {4*tid+0..3} at dim+gid and K halves0/16.
      // v1/v3 hold the adjacent8 dimensions. No CUTLASS unpack is applied.
      // Source/destination layout inversion is checked by verify_cpu.py.
      // All addresses are16B aligned; every lane participates in ldmatrix.
      uint32_t v0, v1, v2, v3;
      const int aligned_dim = dim & ~15;
      ldmatrix_load_a_packed_16x32_bytes_trans<KV_STRIDE>(
          v0, v1, v2, v3, v, ks * 32, aligned_dim, lane);
      b0 = (dim & 8) ? v1 : v0;
      b1 = (dim & 8) ? v3 : v2;
    } else {
      d2_load_b_fp8<KV_STRIDE>(b0, b1, v, ks * 32, dim, lane);
    }
    uint32_t a00, a01, a02, a03, a10, a11, a12, a13;'''
def digest(raw):return hashlib.sha256(raw).hexdigest()
def edits():return {MG:[(OLD_CALL,NEW_CALL)],WARP:[(OLD_TEMPLATE,NEW_TEMPLATE),(OLD_BODY,NEW_BODY)]}
def write_equal(p,raw):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():
  if p.read_bytes()!=raw:raise RuntimeError('Refuse different file: '+str(p))
 else:p.write_bytes(raw)
def prepare():
 upstream,candidate={},{}
 for p in sorted((UPSTREAM/'data/include/flashinfer/attention/sparse_mla_sm120').rglob('*')):
  if not p.is_file():continue
  rel=p.relative_to(UPSTREAM).as_posix();raw=p.read_bytes();upstream[rel]=digest(raw)
  if rel in edits():
   text=raw.decode()
   for old,new in edits()[rel]:
    if text.count(old)!=1:raise RuntimeError('Source anchor drift: '+rel)
    text=text.replace(old,new,1)
   raw=text.encode()
  target=ROOT/'include'/p.relative_to(UPSTREAM/'data/include');write_equal(target,raw)
  candidate[target.relative_to(ROOT).as_posix()]=digest(raw)
 rel='data/csrc/sparse_mla_sm120/prefill_dispatch.cu';raw=(UPSTREAM/rel).read_bytes();upstream[rel]=digest(raw)
 anchor='#include <flashinfer/attention/sparse_mla_sm120/execution/prefill_launch.cuh>'
 text=raw.decode()
 if text.count(anchor)!=1:raise RuntimeError('Dispatcher drift')
 raw=text.replace(anchor,'#include "'+str(ROOT/'include/flashinfer/attention/sparse_mla_sm120/execution/prefill_launch.cuh')+'"',1).encode()
 target=ROOT/'csrc/prefill_dispatch.cu';write_equal(target,raw);candidate[target.relative_to(ROOT).as_posix()]=digest(raw)
 for p in sorted((UPSTREAM/'data/csrc/sparse_mla_sm120').glob('*')):
  if p.is_file():upstream[p.relative_to(UPSTREAM).as_posix()]=digest(p.read_bytes())
 for rel in ['jit/mla.py','mla/_sparse_mla_sm120/_execution.py']:upstream[rel]=digest((UPSTREAM/rel).read_bytes())
 key=digest(json.dumps(candidate,sort_keys=True).encode())[:16]
 m=dict(schema=1,candidate='task4_attention_second',variant='native_transposed_PV_B_raw_layout_v1',upstream=str(UPSTREAM),
  upstream_sha256=upstream,candidate_sha256=candidate,module_name='task4_sparse_mla_sm120_native_PV_B_'+key,
  activated=False,GPU_validated=False,scope='DSV4/H64/BF16-QK/MG2/dual; native transposed byte LDSM for paired PV B')
 write_equal(ROOT/'manifest.json',(json.dumps(m,indent=2)+'\n').encode());return m
if __name__=='__main__':
 m=prepare();print(json.dumps({k:m[k] for k in ['candidate','variant','module_name','activated','GPU_validated']},indent=2))
