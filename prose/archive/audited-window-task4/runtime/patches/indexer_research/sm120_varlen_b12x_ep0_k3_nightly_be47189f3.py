"""Inactive nightly-be47189f3 profile; import has no runtime side effects."""
from sm120_varlen_overlay_core import install_profile, install_worker_profile
PROFILE = "vllm-nightly-be47189f3"
EXPECTED_SOURCES = {'v1/attention/backends/mla/indexer.py': '143db09911bc6761a8eed27a81c8b222b0a6aca348ebd292da15f37e459f93fe', 'v1/attention/ops/metadata.py': '84c0d0f0d1a6147720caaa21a5da473656e6346731c94b469123639a165b645f', 'model_executor/layers/sparse_attn_indexer.py': 'a94f115e837a16fbaaeb67ea79157a55d49d50b7f54a0ed0048a556ad02af340', 'model_executor/layers/indexer_topk.py': 'a40cb7da281c1e1690f97fa5edbe762f6d601b4ecd4e9562e1d105a6318f6587', 'utils/deep_gemm.py': 'e1374206aa0f943a3ef3f69b6c7739e0872670624c386bb51eacd417fe7fef86', 'third_party/deep_gemm/_C.py': '17d10da82da55d9eab32902c4fbcba5dbac0cbb32c480f772ddc3585237e40d7', 'third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_paged_mqa_logits.cuh': 'bbf7f7fb397adaa54bcf16eff299cb340edc380b1f0fe0c2b5a23c604454804e', 'third_party/deep_gemm/include/deep_gemm/scheduler/sm120_paged_mqa_logits.cuh': '6d11444e533a7adeaacc760eee73841df1198b260b1c71e28cdc0aa240636b89', 'third_party/deep_gemm/_C_extension.abi3.so': '78f743004a9cdb6e90e01ac8acd9586084f7491587a4ddec881e66e641167157'}

def install(config=None):
    return install_profile(PROFILE, EXPECTED_SOURCES, config)

class Task3VarlenWorkerExtension:
    def init_worker_extension(self):
        result = install_worker_profile(self, PROFILE, EXPECTED_SOURCES)
        from vllm.logger import init_logger
        init_logger(__name__).info("task3 SM120 varlen overlay: %s", result)
