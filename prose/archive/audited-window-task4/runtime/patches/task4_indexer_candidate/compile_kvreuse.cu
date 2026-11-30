// CPU-only compile probe. This source never launches a GPU kernel.
#include "/home/zoujiarui/aiinfra/task4/runtime/patches/task4_indexer_candidate/sm120_fp8_mqa_logits_kvreuse.cuh"
void* task4_kvreuse_kernel_address() {
    return reinterpret_cast<void*>(&deep_gemm::task4_sm120_fp8_mqa_logits_kvreuse<64,128,true,2,128,2,3,188,128,256,float>);
}
