"""Opt-in SM120 varlen indexer for task3 B12X EP4/DP4/TP1 DSpark K3.

Attention retains rank-local query ownership. AgRs expands only the later MoE
activation, so EP indices must never replace the indexer's local request IDs.
No installed vLLM/B12X sources are modified; import itself has no side effects.
"""
from __future__ import annotations

import ast
import functools
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import sm120_varlen_overlay_core as core
from sm120_varlen_b12x_ep0_k3_nightly_be47189f3 import EXPECTED_SOURCES as EP0_SOURCES

PROFILE = "vllm-nightly-be47189f3-ep4-local-attention"
MARKER = "TASK3_SM120_VARLEN_EP1_K3_LOCAL_ATTENTION_V1"
EXPECTED_SOURCES = dict(EP0_SOURCES)
EXPECTED_SOURCES.update({
    "models/deepseek_v4/nvidia/model.py": "f711e9ae79e06bdf58e435a90d47bdd0e29d5833c829221bd0072118586d81c9",
    "model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py": "7c1b41fbfe1a78cab47be466cb152a450fec5e9557d47ad8172e2df8c3d81f8a",
    "v1/worker/gpu/attn_utils.py": "6dad71363ac7d0035eb67d7d66dc65bb0a9b9e44fedc845f05e9589d63797215",
    "v1/worker/worker_base.py": "66bd8acb2e022c2f916807db17d01bbadaad7973e1024e0597724eb20a7dc3b7",
    "v1/worker/gpu/model_runner.py": "3d5b41570da45f995ab8f748bf5b650e1dc8599f7a453547d5bb8a0c3f26f004",
    "v1/worker/gpu_worker.py": "df796198fbfc1576d6c8c647ba875b7f1bca3e70a9c5a09cbc45f733f84512e4",
})


def eligible_config(config: Any) -> bool:
    p = getattr(config, "parallel_config", None)
    if p is None or getattr(p, "enable_expert_parallel", None) is not True:
        return False
    # Reuse the EP0 architecture/precision/spec checks through a read-only view.
    # Do not mutate the active engine config to satisfy another profile.
    local_parallel = SimpleNamespace(
        tensor_parallel_size=getattr(p, "tensor_parallel_size", None),
        data_parallel_size=getattr(p, "data_parallel_size", None),
        enable_expert_parallel=False,
        enable_eplb=getattr(p, "enable_eplb", False),
        decode_context_parallel_size=getattr(p, "decode_context_parallel_size", None),
        prefill_context_parallel_size=getattr(p, "prefill_context_parallel_size", None),
    )
    view = SimpleNamespace(
        model_config=getattr(config, "model_config", None),
        parallel_config=local_parallel,
        attention_config=getattr(config, "attention_config", None),
        kernel_config=getattr(config, "kernel_config", None),
        speculative_config=getattr(config, "speculative_config", None),
    )
    return (
        core.eligible_config(view)
        and getattr(p, "pipeline_parallel_size", None) == 1
        and getattr(p, "all2all_backend", None) == "allgather_reducescatter"
        and not getattr(p, "enable_dbo", False)
        and getattr(config, "lora_config", None) is None
    )


def source_boundary_evidence(vllm_root: Path, config: Any) -> dict[str, Any]:
    """Check the actual model's local-attention boundary without importing it."""
    path = vllm_root / "models/deepseek_v4/nvidia/model.py"
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_use_sequence_parallel")
    ns = {"VllmConfig": Any, "MEGA_MOE_BACKENDS": set()}
    code = ast.Module(body=[fn], type_ignores=[])
    exec(compile(code, str(path), "exec"), ns)
    if ns["_use_sequence_parallel"](config):
        raise RuntimeError("EP indexer requires rank-local attention; SP became active")
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4DecoderLayer")
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    calls = [(n.lineno, n.func.attr) for n in ast.walk(forward)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "self"
             and n.func.attr in ("attn", "ffn")]
    if [name for _, name in sorted(calls)] != ["attn", "ffn"]:
        raise RuntimeError("Decoder attention/MoE ordering changed")
    indexer = ast.parse((vllm_root / core.INDEXER).read_text())
    builder = next(n for n in indexer.body if isinstance(n, ast.ClassDef) and n.name == core.BUILDER)
    ep_attrs = [n.attr for n in ast.walk(builder) if isinstance(n, ast.Attribute)
                and n.attr in ("enable_expert_parallel", "ep_rank", "ep_size", "expert_map", "data_parallel_rank")]
    if ep_attrs:
        raise RuntimeError("Indexer builder now depends on MoE expert ownership")
    return {
        "sequence_parallel": False, "attention_then_moe": calls,
        "indexer_expert_ownership_attributes": ep_attrs,
        "query_ownership": "rank_local_request_id",
        "moe_transport": "post_attention_AgRs_prepare_finalize",
        "idle_rank": "local_zero_query_dummy_has_zero_context_no_remote_KV",
    }


def validate_runtime_groups(tp: Any, dp: Any, ep: Any) -> dict[str, int]:
    sizes = {name: int(getattr(group, "world_size", -1))
             for name, group in (("tp", tp), ("dp", dp), ("ep", ep))}
    if sizes != {"tp": 1, "dp": 4, "ep": 4}:
        raise RuntimeError(f"Unqualified runtime groups: {sizes}")
    dp_rank = int(getattr(dp, "rank_in_group", -1))
    ep_rank = int(getattr(ep, "rank_in_group", -1))
    if not (0 <= dp_rank < 4 and dp_rank == ep_rank):
        raise RuntimeError("TP1 DP4 EP4 rank ownership is inconsistent")
    return {**sizes, "dp_rank": dp_rank, "ep_rank": ep_rank}


def make_build_wrapper(original, patched, platform_enabled):
    @functools.wraps(original)
    def build(self, *args, **kwargs):
        if platform_enabled() and eligible_config(self.vllm_config):
            return patched(self, *args, **kwargs)
        return original(self, *args, **kwargs)
    build._task3_sm120_varlen_overlay = MARKER
    return build


def install(config=None):
    import vllm
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_tp_group, get_dp_group, get_ep_group
    from vllm.model_executor.layers.fused_moe import b12x
    from vllm.v1.attention.backends.mla import indexer

    config = get_current_vllm_config() if config is None else config
    if not eligible_config(config):
        raise RuntimeError("EP varlen requires B12X EP4/DP4/TP1/PP1, AgRs, DSpark K3, FP8 indexer, no DBO/LoRA/CP/adaptive")
    if not getattr(b12x.B12xExperts, "_task3_ep_research_v2", False):
        raise RuntimeError("EP varlen requires the qualified task3 B12X EP v2 adapter")
    groups = validate_runtime_groups(get_tp_group(), get_dp_group(), get_ep_group())
    root = Path(vllm.__file__).resolve().parent
    hashes = core.verify_sources(root, EXPECTED_SOURCES)
    boundary = source_boundary_evidence(root, config)

    def platform_enabled():
        p = indexer.current_platform
        return p.is_cuda() and p.is_device_capability_family(120) and indexer.has_deep_gemm()
    if not platform_enabled() or indexer._supports_native_decode(4):
        raise RuntimeError("Expected reviewed SM120 flattened K3 next_n=1 indexer")
    previous = getattr(indexer, "_task3_sm120_varlen_overlay_state", None)
    if previous is not None:
        if previous["profile"] != PROFILE:
            raise RuntimeError("A different varlen profile is already active")
        return {**previous, "already_installed": True}
    cls = getattr(indexer, core.BUILDER)
    original_build, original_capability = cls.build, indexer._supports_varlen_paged_mqa_logits
    source_path = root / core.INDEXER
    for fn in (original_build, original_capability):
        if hasattr(fn, "__wrapped__") or Path(fn.__code__.co_filename).resolve() != source_path:
            raise RuntimeError("Existing indexer wrapper requires a reviewed composition")
    patched = core.compile_patched_build(source_path.read_text(), original_build, str(source_path) + ":task3-ep1")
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
    cls.build = wrapped
    indexer._supports_varlen_paged_mqa_logits = supports_varlen
    state = {
        "installed": True, "already_installed": False, "profile": PROFILE,
        "configuration": "B12X EP4 DP4 TP1 DSpark K3",
        "mechanism": "rank-local adjacent query pairing; persistent zero-query dummy",
        "source_hashes": hashes, "runtime_groups": groups,
        "source_boundary": boundary, "gpu_correctness_validated": False,
        "performance_validated": False,
    }
    indexer._task3_sm120_varlen_overlay_state = state
    return state


class Task3VarlenWorkerExtension:
    def init_worker_extension(self):
        lifecycle = core.validate_worker_hook(self)
        state = install(self.vllm_config)
        from vllm.logger import init_logger
        init_logger(__name__).info("task3 SM120 EP varlen overlay: %s",
                                   {**state, "worker_hook": lifecycle})
