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
OLD_IO_ID='    const int io_tid = threadIdx.x - N_MATH_WARPS * 32;'
NEW_IO_ID="""    const int io_tid = threadIdx.x - N_MATH_WARPS * 32;
    constexpr bool TASK4_SPLIT_IO = MT == ModelType::DSV4 && NUM_HEADS == 64 &&
        QkMode == QkComputeMode::BF16 && MG_N_HG == 2 && DUAL_CACHE;
    // TASK4_PARALLEL_FOOTER_V1. Lower64 IO lanes issue bulk payload/address;
    // upper64 independently gather footer scales before the existing handoff.
    const int gather_tid = TASK4_SPLIT_IO ? (io_tid & (BI - 1)) : io_tid;"""
OLD_LOAD="""    auto load_idx = [&](int t) -> int {
      if (t >= loop_bound || io_tid >= BI) return -1;
      if constexpr (DUAL_CACHE) {
        const bool is_main = t < main_ni;
        if (is_main ? (t * BI + io_tid >= topk_len)
                    : ((t - main_ni) * BI + io_tid >= topk_len_extra)) {
          return -1;
        }
        const int32_t* p = is_main ? (idx_base + t * BI) : (idx_base_extra + (t - main_ni) * BI);
        return __ldg(p + io_tid);
      } else {
        return (t * BI + io_tid < topk_len) ? __ldg(idx_base + t * BI + io_tid) : -1;
      }
    };"""
NEW_LOAD=OLD_LOAD.replace('io_tid','gather_tid')
# Each scale call is unchanged except upper64 thread ownership and local index.
SCALE_CALLS=[
"""            io_gather_scales<MT, PAGE_EXTRA, BI, IO_THREADS>(sm.kv_scale_buf(buf), staged,
                                                             KV_cache_extra, io_tid,
                                                             extra_page_stride_bytes, pg_extra);""",
"""            io_gather_scales<MT, PAGE_MAIN, BI, IO_THREADS>(sm.kv_scale_buf(buf), staged, KV_cache,
                                                            io_tid, kv_stride_bytes, pg_main);""",
"""          io_gather_scales<MT, PAGE_MAIN, BI, IO_THREADS>(sm.kv_scale_buf(buf), staged, KV_cache,
                                                          io_tid, kv_stride_bytes, pg_main);"""]
def io_edits():
 changes=[(OLD_IO_ID,NEW_IO_ID),(OLD_LOAD,NEW_LOAD)]
 for call in SCALE_CALLS:
  indent=call[:len(call)-len(call.lstrip())]
  new=indent+'if constexpr (TASK4_SPLIT_IO) {\n'+indent+'  if (io_tid >= BI) {\n'+call.replace('io_tid','gather_tid')+'\n'+indent+'  }\n'+indent+'} else {\n'+call+'\n'+indent+'}'
  changes.append((call,new))
 return changes
def digest(raw):return hashlib.sha256(raw).hexdigest()
def edits():return {MG:[(OLD_CALL,NEW_CALL),*io_edits()],WARP:[(OLD_TEMPLATE,NEW_TEMPLATE),(OLD_BODY,NEW_BODY)]}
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
 m=dict(schema=1,candidate='task4_attention_third',variant='native_PV_B_parallel_footer_v1',upstream=str(UPSTREAM),
  upstream_sha256=upstream,candidate_sha256=candidate,module_name='task4_sparse_mla_sm120_parallel_footer_'+key,
  comparison_reference='task4_attention_second',comparison_reference_manifest_sha256=digest((ROOT.parent/'task4_attention_second/manifest.json').read_bytes()),
  activated=False,GPU_validated=False,scope='DSV4/H64/BF16-QK/MG2/dual; native PV plus64 bulk IO/64 footer IO')
 write_equal(ROOT/'manifest.json',(json.dumps(m,indent=2)+'\n').encode());return m
if __name__=='__main__':
 m=prepare();print(json.dumps({k:m[k] for k in ['candidate','variant','module_name','activated','GPU_validated']},indent=2))
