// CPU-only probe, no kernel launch.
#include "/home/zoujiarui/aiinfra/task4/runtime/patches/task4_indexer_candidate/sm120_fp8_mqa_logits_fragpair.cuh"
void* task4_fragpair_kernel_address() { return reinterpret_cast<void*>(&deep_gemm::task4_sm120_fp8_mqa_logits_fragpair<64,128,true,2,128,2,3,188,128,256,float>); }
