// Compile only; this file is never loaded or launched by the CPU checks.
#include "/home/zoujiarui/aiinfra/task4/runtime/patches/task4_attention_second/include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh"
template __global__ void sparse_mla_prefill_mg_dual_kernel<ModelType::DSV4,QkComputeMode::BF16,64,0,2,2>(
 const bf16*,const uint8_t*,const int32_t*,const uint8_t*,const int32_t*,bf16*,float*,const float*,__grid_constant__ const PrefillColdParams);
template __global__ void sparse_mla_prefill_mg_dual_fulltile_kernel<ModelType::DSV4,64,0,0,2>(
 const bf16*,const uint8_t*,const int32_t*,const uint8_t*,const int32_t*,bf16*,float*,const float*,__grid_constant__ const PrefillColdParams);
// Explicit non-target control verifies the constexpr fallback compiles.
template __global__ void sparse_mla_prefill_mg_dual_kernel<ModelType::DSV4,QkComputeMode::BF16,32,0,2,2>(
 const bf16*,const uint8_t*,const int32_t*,const uint8_t*,const int32_t*,bf16*,float*,const float*,__grid_constant__ const PrefillColdParams);
