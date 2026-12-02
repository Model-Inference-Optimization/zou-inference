#pragma once

#include <cutlass/bfloat16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>
#include <deep_gemm/epilogue/operators.cuh>

namespace task3_cta_pair_reduce {

template <typename cd_dtype_t, uint32_t kSplitKFactor,
          typename epilogue_type_t = ::deep_gemm::epilogue::operators::Identity>
__global__ void sm120_split_k_reduce_impl(
    cd_dtype_t* gmem_d,
    const float* __restrict__ workspace,
    uint32_t shape_m, uint32_t shape_n,
    int stride_cd_m, int stride_cd_n,
    const cd_dtype_t* gmem_c, int stride_c_m, int stride_c_n,
    bool with_alpha, float alpha) {
    cudaGridDependencySynchronize();

    const uint32_t flat = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t extent = shape_m * shape_n;
    // Each active thread reduces one aligned pair. Host launch ABI is retained.
    if constexpr (std::is_same_v<cd_dtype_t, cutlass::bfloat16_t>) {
    if (stride_cd_n == 1 && stride_cd_m == shape_n &&
        (gmem_c == nullptr || (stride_c_n == 1 && stride_c_m == shape_n)) &&
        (extent & 1u) == 0u &&
        (reinterpret_cast<uintptr_t>(workspace) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(gmem_d) & 3u) == 0u &&
        (gmem_c == nullptr || (reinterpret_cast<uintptr_t>(gmem_c) & 3u) == 0u)) {
        const uint32_t pair = blockIdx.x * (blockDim.x / 2u) + threadIdx.x;
        if (threadIdx.x >= blockDim.x / 2u) return;
        if (pair >= extent / 2u) return;
        const float2* __restrict__ ws2 = reinterpret_cast<const float2*>(workspace);
        float2 sum2 = ws2[pair];
        #pragma unroll
        for (uint32_t s = 1; s < kSplitKFactor; ++s) {
            const float2 next = ws2[s * (extent / 2u) + pair];
            sum2.x += next.x;
            sum2.y += next.y;
        }
        if (with_alpha) {
            sum2.x *= alpha;
            sum2.y *= alpha;
        }
        if (gmem_c != nullptr) {
            const __nv_bfloat162 c = reinterpret_cast<const __nv_bfloat162*>(gmem_c)[pair];
            const float2 cf = __bfloat1622float2(c);
            sum2.x += cf.x;
            sum2.y += cf.y;
        }
        reinterpret_cast<__nv_bfloat162*>(gmem_d)[pair] = __floats2bfloat162_rn(sum2.x, sum2.y);
        return;
    }
    }
    const uint32_t idx = flat;
    const uint32_t total = shape_m * shape_n;
    if (idx >= total)
        return;

    const uint32_t row = idx / shape_n;
    const uint32_t col = (idx % shape_n);
    const uint32_t ws_stride = shape_m * shape_n;

    float sum = workspace[idx];
    #pragma unroll
    for (uint32_t s = 1; s < kSplitKFactor; ++s)
        sum += workspace[s * ws_stride + idx];

    if (with_alpha)
        sum *= alpha;
    if (gmem_c != nullptr)
        sum += static_cast<float>(gmem_c[static_cast<int64_t>(row) * stride_c_m + static_cast<int64_t>(col) * stride_c_n]);
    gmem_d[static_cast<int64_t>(row) * stride_cd_m + static_cast<int64_t>(col) * stride_cd_n] = cd_dtype_t(sum);
}

} // namespace deep_gemm
