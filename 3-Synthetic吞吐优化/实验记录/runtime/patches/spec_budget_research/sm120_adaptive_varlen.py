"""Opt-in SM120 variable-length metadata for adaptive DSpark verification.

Import is inert: installation is explicit, process-local, and must precede
metadata builders and graph capture. It does not change installed source files,
the sampling algorithm, scheduled benchmark requests, weights, or precision.
"""
from __future__ import annotations

import ast
import functools
import hashlib
import importlib.util
from pathlib import Path
from typing import Any

PROFILE = "vllm-nightly-be47189f3-sm120-adaptive-k3"
MARKER = "TASK3_SM120_ADAPTIVE_VARLEN_K3_V1"
CORE_SHA256 = "abd4ed0bce2c31322b3f744a27bc95b6c610bcb4cf0aeb37affda5975ac7cedf"
EXPECTED_SOURCES = {
    "v1/attention/backends/mla/indexer.py": "143db09911bc6761a8eed27a81c8b222b0a6aca348ebd292da15f37e459f93fe",
    "v1/attention/ops/metadata.py": "84c0d0f0d1a6147720caaa21a5da473656e6346731c94b469123639a165b645f",
    "v1/attention/backend.py": "5284a20eb01f48914f2542cee17fa0b8bdd9b17be10909d5ea096c9f6a6d17f0",
    "v1/attention/backends/utils.py": "d57305419b17f5e64aefe96d8f358fc1ed75f1d725be692ededfdd1c3af8e048",
    "v1/attention/backends/mla/sparse_swa.py": "bd694cc1b54b9ec30ed8a047093961a6efdda5ee057b6798903e0e31cbbd62db",
    "models/deepseek_v4/sparse_mla.py": "63e7c8b75f59fd20607f36c61e4947d0369c1c2107ee1f30fbbc8e7b879df168",
    "models/deepseek_v4/nvidia/flashinfer_sparse.py": "6db441e2e26f5ee03d07c596c2770df5106bd48de12b691a98bde5be9081c8a3",
    "models/deepseek_v4/nvidia/model.py": "f711e9ae79e06bdf58e435a90d47bdd0e29d5833c829221bd0072118586d81c9",
    "model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py": "7c1b41fbfe1a78cab47be466cb152a450fec5e9557d47ad8172e2df8c3d81f8a",
    "model_executor/layers/sparse_attn_indexer.py": "a94f115e837a16fbaaeb67ea79157a55d49d50b7f54a0ed0048a556ad02af340",
    "model_executor/layers/indexer_topk.py": "a40cb7da281c1e1690f97fa5edbe762f6d601b4ecd4e9562e1d105a6318f6587",
    "utils/deep_gemm.py": "e1374206aa0f943a3ef3f69b6c7739e0872670624c386bb51eacd417fe7fef86",
    "third_party/deep_gemm/_C.py": "17d10da82da55d9eab32902c4fbcba5dbac0cbb32c480f772ddc3585237e40d7",
    "third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_paged_mqa_logits.cuh": "bbf7f7fb397adaa54bcf16eff299cb340edc380b1f0fe0c2b5a23c604454804e",
    "third_party/deep_gemm/include/deep_gemm/scheduler/sm120_paged_mqa_logits.cuh": "6d11444e533a7adeaacc760eee73841df1198b260b1c71e28cdc0aa240636b89",
    "third_party/deep_gemm/_C_extension.abi3.so": "78f743004a9cdb6e90e01ac8acd9586084f7491587a4ddec881e66e641167157",
    "v1/worker/gpu/spec_decode/adaptive_verification.py": "a865c39ab0191432bc7d43ecb5e3a984081d9f596324dda6424712f6fec6dd36",
}


def load_core():
    """Load only the reviewed, inert AST helper by its exact sibling path."""
    path = Path(__file__).resolve().parent.parent / "indexer_research/sm120_varlen_overlay_core.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != CORE_SHA256:
        raise RuntimeError("SM120 varlen core changed; re-review before composition")
    spec = importlib.util.spec_from_file_location("_task3_reviewed_varlen_core", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def eligible_config(config: Any) -> bool:
    model = getattr(config, "model_config", None)
    parallel = getattr(config, "parallel_config", None)
    spec = getattr(config, "speculative_config", None)
    attention = getattr(config, "attention_config", None)
    kernel = getattr(config, "kernel_config", None)
    if any(item is None for item in (model, parallel, spec, attention, kernel)):
        return False
    hf = getattr(model, "hf_text_config", None) or getattr(model, "hf_config", None)
    resolver = getattr(attention, "resolve_indexer_kv_dtype", None)
    kv_dtype = resolver("fp8") if callable(resolver) else getattr(attention, "indexer_kv_dtype", None)
    ep = getattr(parallel, "enable_expert_parallel", None)
    return (
        "DeepseekV4ForCausalLM" in (getattr(hf, "architectures", ()) or ())
        and getattr(hf, "index_head_dim", None) == 128
        and getattr(hf, "index_n_heads", None) == 64
        and getattr(hf, "index_topk", None) == 512
        and getattr(parallel, "tensor_parallel_size", None) == 1
        and getattr(parallel, "data_parallel_size", None) == 4
        and getattr(parallel, "pipeline_parallel_size", None) == 1
        and type(ep) is bool
        and (not ep or getattr(parallel, "all2all_backend", None) == "allgather_reducescatter")
        and not getattr(parallel, "enable_eplb", False)
        and not getattr(parallel, "enable_dbo", False)
        and getattr(parallel, "decode_context_parallel_size", None) == 1
        and getattr(parallel, "prefill_context_parallel_size", None) == 1
        and getattr(kernel, "moe_backend", None) == "b12x"
        and kv_dtype == "fp8"
        and getattr(spec, "method", None) == "dspark"
        and getattr(spec, "num_speculative_tokens", None) == 3
        and getattr(spec, "enable_adaptive_verification", None) is True
        and not getattr(spec, "prefill_context_kv_only", False)
        and getattr(config, "lora_config", None) is None
    )


def validate_runtime_groups(tp: Any, dp: Any, ep: Any = None, *, ep_enabled: bool) -> dict:
    sizes = {"tp": int(getattr(tp, "world_size", -1)),
             "dp": int(getattr(dp, "world_size", -1))}
    dp_rank = int(getattr(dp, "rank_in_group", -1))
    if sizes != {"tp": 1, "dp": 4} or not 0 <= dp_rank < 4:
        raise RuntimeError(f"Unqualified TP/DP groups: {sizes}, rank={dp_rank}")
    result = {**sizes, "dp_rank": dp_rank, "ep_enabled": ep_enabled}
    if ep_enabled:
        ep_size = int(getattr(ep, "world_size", -1))
        ep_rank = int(getattr(ep, "rank_in_group", -1))
        if ep_size != 4 or ep_rank != dp_rank:
            raise RuntimeError("EP4 expert ownership must align with DP4 local attention")
        result.update(ep=ep_size, ep_rank=ep_rank)
    return result


def source_boundary_evidence(root: Path, config: Any) -> dict:
    """Inspect actual target code, without importing torch or vLLM."""
    model_path = root / "models/deepseek_v4/nvidia/model.py"
    tree = ast.parse(model_path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_use_sequence_parallel")
    namespace = {"VllmConfig": Any, "MEGA_MOE_BACKENDS": set()}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(model_path), "exec"), namespace)
    if namespace["_use_sequence_parallel"](config):
        raise RuntimeError("Adaptive SM120 profile requires local, unsharded queries")
    layer = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4DecoderLayer")
    forward = next(n for n in layer.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    calls = sorted((n.lineno, n.func.attr) for n in ast.walk(forward)
                   if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                   and isinstance(n.func.value, ast.Name) and n.func.value.id == "self"
                   and n.func.attr in ("attn", "ffn"))
    if [name for _, name in calls] != ["attn", "ffn"]:
        raise RuntimeError("Target attention/MoE ordering changed")
    return {"sequence_parallel": False, "attention_then_moe": calls,
            "query_owner": "rank_local_request_id_from_device_query_start_loc",
            "cpu_boundaries": "placeholder distribution; same decode/prefill totals",
            "sampling": "native adaptive admission/compaction/rejection unchanged"}


def make_build_wrapper(original, patched, platform_enabled):
    @functools.wraps(original)
    def build(self, *args, **kwargs):
        if platform_enabled() and eligible_config(self.vllm_config):
            return patched(self, *args, **kwargs)
        return original(self, *args, **kwargs)
    build._task3_sm120_varlen_overlay = MARKER
    return build


def install(config=None):
    """Install after CUDA/rank init and before model/metadata/graph construction.

    EP4 requires the B12X EP v2 adapter to have been installed first. The caller
    owns worker lifecycle validation and logging. All patches stay in this worker.
    """
    import vllm
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_tp_group, get_dp_group, get_ep_group
    from vllm.v1.attention.backends.mla import indexer

    config = get_current_vllm_config() if config is None else config
    if not eligible_config(config):
        raise RuntimeError("Adaptive SM120 profile requires B12X TP1 DP4 PP1, EP0 or EP4/AgRs, DSpark K3 adaptive, FP8 indexer, no DBO/LoRA/CP")
    ep_enabled = config.parallel_config.enable_expert_parallel
    if ep_enabled:
        from vllm.model_executor.layers.fused_moe import b12x
        if not getattr(b12x.B12xExperts, "_task3_ep_research_v2", False):
            raise RuntimeError("EP4 adaptive profile requires task3 B12X EP v2 first")
    groups = validate_runtime_groups(get_tp_group(), get_dp_group(),
                                     get_ep_group() if ep_enabled else None,
                                     ep_enabled=ep_enabled)
    core = load_core()
    root = Path(vllm.__file__).resolve().parent
    hashes = core.verify_sources(root, EXPECTED_SOURCES)
    boundary = source_boundary_evidence(root, config)

    def platform_enabled():
        platform = indexer.current_platform
        return platform.is_cuda() and platform.is_device_capability_family(120) and indexer.has_deep_gemm()

    if not platform_enabled() or indexer._supports_native_decode(4):
        raise RuntimeError("Expected SM120 flattened K3 next_n=1 implementation")
    previous = getattr(indexer, "_task3_sm120_varlen_overlay_state", None)
    if previous is not None:
        if previous["profile"] != PROFILE or previous["runtime_groups"] != groups:
            raise RuntimeError("Another indexer profile is active; use a fresh worker")
        return {**previous, "already_installed": True}
    cls = getattr(indexer, core.BUILDER)
    original_build = cls.build
    original_capability = indexer._supports_varlen_paged_mqa_logits
    path = root / core.INDEXER
    for function in (original_build, original_capability):
        if hasattr(function, "__wrapped__") or Path(function.__code__.co_filename).resolve() != path:
            raise RuntimeError("Unreviewed indexer runtime wrapper cannot be stacked")
    patched = core.compile_patched_build(path.read_text(), original_build, str(path) + ":task3-adaptive")
    wrapped = make_build_wrapper(original_build, patched, platform_enabled)

    @functools.wraps(original_capability)
    def supports_varlen():
        if original_capability():
            return True
        if not platform_enabled():
            return False
        try:
            current = get_current_vllm_config()
        except (AssertionError, RuntimeError):
            return False
        return eligible_config(current)

    supports_varlen._task3_sm120_varlen_overlay = MARKER
    # This capability selects the real device-qsl metadata kernel and existing
    # SM120 next_n=1 paged-MQA implementation. No adaptive gate is disabled.
    cls.build = wrapped
    indexer._supports_varlen_paged_mqa_logits = supports_varlen
    state = {"installed": True, "already_installed": False, "profile": PROFILE,
             "marker": MARKER, "configuration": "B12X TP1 DP4 K3 adaptive",
             "runtime_groups": groups, "source_hashes": hashes,
             "source_boundary": boundary,
             "mechanism": "device-qsl varlen rows; persistent zero-query dummy",
             "draft_compute_reduced": False, "dbo_supported": False,
             "gpu_correctness_validated": False, "performance_validated": False}
    indexer._task3_sm120_varlen_overlay_state = state
    return state
