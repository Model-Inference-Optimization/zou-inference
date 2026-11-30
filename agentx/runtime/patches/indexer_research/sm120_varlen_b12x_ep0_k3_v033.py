"""Inactive vLLM 0.33.0 source profile; import has no runtime side effects."""
from sm120_varlen_overlay_core import install_profile, install_worker_profile
PROFILE = "vllm-0.33.0"
EXPECTED_SOURCES = {'v1/attention/backends/mla/indexer.py': '6457fb5a755ca53addce7731cb56770493371ad9f3728251e7ff33515b67965c', 'v1/attention/ops/metadata.py': '5d7c9d8729bc2f1170a52e3f73859b820d8d11856ca2932a72d96c10c1b472a4', 'model_executor/layers/sparse_attn_indexer.py': 'c566121e5727db57241d86fa78c9113d5c032dcba601605fbe60d81bdea5a480', 'model_executor/layers/indexer_topk.py': '4dc91f83043c659304e0f0808bd9082574f919361b0b12f7c87fef5e261469bb', 'utils/deep_gemm.py': '0c84d8960edc4e613b79678d3394a2ad6fd3c53b1530a83c2bdaf407dfe41e00', 'third_party/deep_gemm/_C.py': '7c1197520bf2aaefd02abbec05ee1708b7087ea954ed587a06300665039c5d7f', 'third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_paged_mqa_logits.cuh': 'bbf7f7fb397adaa54bcf16eff299cb340edc380b1f0fe0c2b5a23c604454804e', 'third_party/deep_gemm/include/deep_gemm/scheduler/sm120_paged_mqa_logits.cuh': '6d11444e533a7adeaacc760eee73841df1198b260b1c71e28cdc0aa240636b89'}

EXPECTED_SOURCES["third_party/deep_gemm/_C_extension.abi3.so"] = "dc1eca56dff54f56c35eb69d7287576a5d076668e9b238c0338f463bfd099c61"

def install(config=None):
    return install_profile(PROFILE, EXPECTED_SOURCES, config)

class Task3VarlenWorkerExtension:
    def init_worker_extension(self):
        result = install_worker_profile(self, PROFILE, EXPECTED_SOURCES)
        from vllm.logger import init_logger
        init_logger(__name__).info("task3 SM120 varlen overlay: %s", result)
