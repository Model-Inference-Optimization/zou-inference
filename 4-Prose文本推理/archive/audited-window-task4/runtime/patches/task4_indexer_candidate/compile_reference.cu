// CPU-only compile probe. This source never launches a GPU kernel.
#include "/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm/third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_mqa_logits.cuh"
void* task4_reference_kernel_address() {
    return reinterpret_cast<void*>(&deep_gemm::sm120_fp8_mqa_logits<64,128,true,2,128,2,3,188,128,256,float>);
}
