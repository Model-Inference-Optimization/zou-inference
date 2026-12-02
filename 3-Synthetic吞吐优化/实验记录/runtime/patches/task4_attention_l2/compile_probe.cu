// Task4 CPU-only CUDA compile probe; exports no launched operation.
#include "include/flashinfer/attention/sparse_mla_sm120/execution/prefill_launch.cuh"
namespace flashinfer::sparse_mla_sm120 {
PrefillLaunchResult task4_compile_masked(
    const bf16* q, const uint8_t* kv, const int32_t* idx, const uint8_t* extra,
    const int32_t* extra_idx, const float* sink, bf16* output, float* lse,
    cudaStream_t stream, const PrefillColdParams& cold) {
  return launch_prefill_mg_dual<ModelType::DSV4, QkComputeMode::BF16, 64, 0, 2, 2>(
      q,kv,idx,extra,extra_idx,sink,output,lse,stream,cold);
}
PrefillLaunchResult task4_compile_fulltile(
    const bf16* q, const uint8_t* kv, const int32_t* idx, const uint8_t* extra,
    const int32_t* extra_idx, const float* sink, bf16* output, float* lse,
    cudaStream_t stream, const PrefillColdParams& cold) {
  return launch_prefill_mg_dual_fulltile<ModelType::DSV4,64,0,0,2>(
      q,kv,idx,extra,extra_idx,sink,output,lse,stream,cold);
}
}
