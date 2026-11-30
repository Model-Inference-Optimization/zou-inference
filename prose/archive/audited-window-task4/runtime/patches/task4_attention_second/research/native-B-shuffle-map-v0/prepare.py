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
      // TASK4_NATIVE_PV_B_V1. A transposed [16 dims x 32 entries] byte
      // fragment has the same K packing as B. Select its low/high8 rows.
      // All addresses are16B aligned; every lane participates in ldmatrix.
      uint32_t v0, v1, v2, v3;
      const int aligned_dim = dim & ~15;
      ldmatrix_load_a_packed_16x32_bytes_trans<KV_STRIDE>(
          v0, v1, v2, v3, v, ks * 32, aligned_dim, lane);
      const uint32_t raw0 = (dim & 8) ? v1 : v0;
      const uint32_t raw1 = (dim & 8) ? v3 : v2;
      // Raw transposed-A packing groups entries as {2t,2t+1,2t+8,2t+9}.
      // B requires {4t,4t+1,4t+2,4t+3}. Select two source lanes' pairs.
      const int tid = lane & 3;
      const int src = (lane & ~3) + 2 * (tid & 1);
      const uint32_t lo0 = __shfl_sync(0xffffffff, raw0, src);
      const uint32_t hi0 = __shfl_sync(0xffffffff, raw0, src + 1);
      const uint32_t lo1 = __shfl_sync(0xffffffff, raw1, src);
      const uint32_t hi1 = __shfl_sync(0xffffffff, raw1, src + 1);
      const uint32_t selector = (tid & 2) ? 0x7632 : 0x5410;
      asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(b0)
                   : "r"(lo0), "r"(hi0), "r"(selector));
      asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(b1)
                   : "r"(lo1), "r"(hi1), "r"(selector));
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
 m=dict(schema=1,candidate='task4_attention_second',variant='native_transposed_PV_B_lane_remap_v1',upstream=str(UPSTREAM),
  upstream_sha256=upstream,candidate_sha256=candidate,module_name='task4_sparse_mla_sm120_native_PV_B_'+key,
  activated=False,GPU_validated=False,scope='DSV4/H64/BF16-QK/MG2/dual; native transposed byte LDSM for paired PV B')
 write_equal(ROOT/'manifest.json',(json.dumps(m,indent=2)+'\n').encode());return m
if __name__=='__main__':
 m=prepare();print(json.dumps({k:m[k] for k in ['candidate','variant','module_name','activated','GPU_validated']},indent=2))
