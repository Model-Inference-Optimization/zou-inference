"""Private, inactive DSV4 UE8M0 K-dequant candidate; stdlib preparation only."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
UPSTREAM=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/flashinfer')
MG='data/include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh'
WARP='data/include/flashinfer/attention/sparse_mla_sm120/compute/warp_tiles.cuh'
OLD_CALL='        qk_bf16_from_fp8_nope_16x8<KV>(qk_grp, sm.q_nope_bf16(0),\n                                       int(sm.q_nope_bf16(1) - sm.q_nope_bf16(0)), kv_gid_base,\n                                       k_sc, lane);'
NEW_CALL='        qk_bf16_from_fp8_nope_16x8<KV, 2,\n            (MT == ModelType::DSV4 && NUM_HEADS == 64 && DUAL_CACHE)>(\n            qk_grp, sm.q_nope_bf16(0),\n            int(sm.q_nope_bf16(1) - sm.q_nope_bf16(0)), kv_gid_base, k_sc, lane);'
OLD_TEMPLATE='template <typename KV, int GROUPS>\n__device__ __forceinline__ void qk_bf16_from_fp8_nope_16x8'
NEW_TEMPLATE='template <typename KV, int GROUPS, bool TASK4_INTEGER_SCALE = false>\n__device__ __forceinline__ void qk_bf16_from_fp8_nope_16x8'
OLD_BODY='      __half2 h2_0 = *reinterpret_cast<__half2*>(&f16x2_0);\n      __half2 h2_1 = *reinterpret_cast<__half2*>(&f16x2_1);\n      float fk0 = __low2float(h2_0) * scale_f, fk1 = __high2float(h2_0) * scale_f;\n      float fk2 = __low2float(h2_1) * scale_f, fk3 = __high2float(h2_1) * scale_f;\n      uint32_t b0, b1;\n      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(b0) : "f"(fk1), "f"(fk0));\n      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(b1) : "f"(fk3), "f"(fk2));'
NEW_BODY='      uint32_t b0, b1;\n      bool integer_scale = false;\n      uint32_t exponent_delta = 0;\n      if constexpr (TASK4_INTEGER_SCALE) {\n        static_assert(KV::SCALE_FORMAT == ScaleFormat::UE8M0_BYTE);\n        // TASK4_INTEGER_K_SCALE_V1. Finite E4M3 values are exact in FP16/BF16.\n        // For scale bytes16..239 every nonzero scaled value is normal FP32\n        // and BF16. Adjust the exponent in packed bits; no rounding changes.\n        const unsigned e = k_scale_gid[blk];\n        integer_scale = e >= 16 && e <= 239 &&\n            (f16x2_0 & 0x7c00u) != 0x7c00u &&\n            (f16x2_0 & 0x7c000000u) != 0x7c000000u &&\n            (f16x2_1 & 0x7c00u) != 0x7c00u &&\n            (f16x2_1 & 0x7c000000u) != 0x7c000000u;\n        exponent_delta = (e - 15u) << 7;\n      }\n      if (integer_scale) {\n        auto scale_pair = [&](uint32_t h) -> uint32_t {\n          const uint32_t delta2 = exponent_delta | (exponent_delta << 16);\n          const uint32_t magnitude = ((h >> 3) & 0x0fff0fffu) + delta2;\n          // Preserve signed zero: a zero FP8 input must not acquire a scale.\n          const uint32_t nz0 = 0u - uint32_t((h & 0x7fffu) != 0);\n          const uint32_t nz1 = 0u - uint32_t((h & 0x7fff0000u) != 0);\n          const uint32_t mask = (nz0 & 0xffffu) | (nz1 << 16);\n          return (h & 0x80008000u) | (magnitude & mask);\n        };\n        b0 = scale_pair(f16x2_0);\n        b1 = scale_pair(f16x2_1);\n      } else {\n        // Exact original arithmetic for extreme scales, NaNs, and all other\n        // model/head/cache specializations.\n        __half2 h2_0 = *reinterpret_cast<__half2*>(&f16x2_0);\n        __half2 h2_1 = *reinterpret_cast<__half2*>(&f16x2_1);\n        float fk0 = __low2float(h2_0) * scale_f, fk1 = __high2float(h2_0) * scale_f;\n        float fk2 = __low2float(h2_1) * scale_f, fk3 = __high2float(h2_1) * scale_f;\n        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(b0) : "f"(fk1), "f"(fk0));\n        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(b1) : "f"(fk3), "f"(fk2));\n      }'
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
 m=dict(schema=1,candidate='task4_attention_second',variant='integer_K_scale_v1',upstream=str(UPSTREAM),
  upstream_sha256=upstream,candidate_sha256=candidate,module_name='task4_sparse_mla_sm120_integer_K_'+key,
  activated=False,GPU_validated=False,scope='DSV4/H64/BF16-QK/MG2/dual; scale16..239 finite E4M3; original fallback')
 write_equal(ROOT/'manifest.json',(json.dumps(m,indent=2)+'\n').encode());return m
if __name__=='__main__':
 m=prepare();print(json.dumps({k:m[k] for k in ['candidate','variant','module_name','activated','GPU_validated']},indent=2))
