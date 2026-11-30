"""Inactive, explicit, process-local SM120 varlen overlay for task3.

No torch/vLLM import or patch occurs when this module is imported.
"""
from __future__ import annotations
import ast
import __future__
import functools
import hashlib
from pathlib import Path
from typing import Any

MARKER = "TASK3_SM120_VARLEN_EP0_K3_PROCESS_OVERLAY_V1"
BUILDER = "DeepseekV32IndexerMetadataBuilder"
INDEXER = "v1/attention/backends/mla/indexer.py"
SOURCE_BEFORE = "            decode_indices = None\n            if self.supports_varlen:\n"
SOURCE_AFTER = """            decode_indices = None
            if self.supports_varlen and num_decode_tokens == 0:
                # TASK3_SM120_VARLEN_EP0_K3_PROCESS_OVERLAY_V1
                # Match sparse_attn_indexer's existing one-row dummy Q.
                seq_lens = self.decode_seq_lens_buffer[:1]
                seq_lens.zero_()
                block_table = self.expanded_block_table_buffer[:1]
                block_table.zero_()
                decode_lens = self.decode_lens_buffer[:1]
                decode_lens.fill_(1)
                decode_indices = self.decode_indices_buffer[:1]
                decode_indices.fill_(num_decodes)
                self.per_req_decode_lens_buffer[:num_decodes].zero_()
                requires_padding = False
            elif self.supports_varlen:
"""


def eligible_config(config: Any) -> bool:
    model = getattr(config, "model_config", None)
    parallel = getattr(config, "parallel_config", None)
    spec = getattr(config, "speculative_config", None)
    attention = getattr(config, "attention_config", None)
    kernel = getattr(config, "kernel_config", None)
    if any(x is None for x in (model, parallel, spec, attention, kernel)):
        return False
    hf = getattr(model, "hf_text_config", None) or getattr(model, "hf_config", None)
    resolver = getattr(attention, "resolve_indexer_kv_dtype", None)
    kv_dtype = resolver("fp8") if callable(resolver) else getattr(attention, "indexer_kv_dtype", None)
    return (
        "DeepseekV4ForCausalLM" in (getattr(hf, "architectures", ()) or ())
        and getattr(hf, "index_head_dim", None) == 128
        and getattr(hf, "index_n_heads", None) == 64
        and getattr(hf, "index_topk", None) == 512
        and getattr(parallel, "tensor_parallel_size", None) == 1
        and getattr(parallel, "data_parallel_size", None) == 4
        and getattr(parallel, "enable_expert_parallel", None) is False
        and not getattr(parallel, "enable_eplb", False)
        and getattr(parallel, "decode_context_parallel_size", None) == 1
        and getattr(parallel, "prefill_context_parallel_size", None) == 1
        and getattr(kernel, "moe_backend", None) == "b12x"
        and kv_dtype == "fp8"
        and getattr(spec, "method", None) == "dspark"
        and getattr(spec, "num_speculative_tokens", None) == 3
        and not getattr(spec, "enable_adaptive_verification", False)
    )


def verify_sources(vllm_root: Path, expected: dict[str, str]) -> dict[str, str]:
    actual = {}
    for relative, digest in expected.items():
        observed = hashlib.sha256((vllm_root / relative).read_bytes()).hexdigest()
        if observed != digest:
            raise RuntimeError(f"task3 SM120 varlen source drift: {relative}")
        actual[relative] = observed
    if INDEXER not in expected:
        raise RuntimeError("profile must pin indexer source")
    return actual


def patched_build_ast(source: str) -> ast.Module:
    """Extract only the reviewed build method; never execute the whole module."""
    tree = ast.parse(source)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == BUILDER]
    if len(classes) != 1:
        raise RuntimeError("expected exactly one indexer builder")
    methods = [n for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name == "build"]
    if len(methods) != 1 or methods[0].decorator_list:
        raise RuntimeError("expected one undecorated indexer build method")
    node = methods[0]
    import textwrap
    function_source = "\n".join(source.splitlines()[node.lineno - 1:node.end_lineno]) + "\n"
    if function_source.count(SOURCE_BEFORE) != 1 or MARKER in function_source:
        raise RuntimeError("expected one unmodified varlen branch inside build")
    function_source = textwrap.dedent(function_source.replace(SOURCE_BEFORE, SOURCE_AFTER, 1))
    result = ast.parse(function_source)
    for item in ast.walk(result):
        if isinstance(item, ast.Name) and item.id in ("super", "__class__"):
            raise RuntimeError("build unexpectedly requires a class closure")
    return result


def compile_patched_build(source: str, original: Any, filename: str) -> Any:
    if original.__closure__:
        raise RuntimeError("build has an unexpected closure")
    tree = patched_build_ast(source)
    namespace = {}
    compiled = compile(tree, filename, "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(compiled, original.__globals__, namespace)
    replacement = namespace["build"]
    if (replacement.__code__.co_argcount, replacement.__code__.co_kwonlyargcount) != (
        original.__code__.co_argcount, original.__code__.co_kwonlyargcount
    ):
        raise RuntimeError("build argument contract changed")
    functools.update_wrapper(replacement, original)
    return replacement


def make_build_wrapper(original: Any, patched: Any, platform_enabled: Any) -> Any:
    @functools.wraps(original)
    def build(self: Any, *args: Any, **kwargs: Any) -> Any:
        if platform_enabled() and eligible_config(self.vllm_config):
            return patched(self, *args, **kwargs)
        return original(self, *args, **kwargs)
    build._task3_sm120_varlen_overlay = MARKER
    return build


def install_profile(profile_name: str, expected: dict[str, str], config: Any = None) -> dict[str, Any]:
    """Call explicitly in a worker after device init and before cache builders."""
    import vllm
    from vllm.config import get_current_vllm_config
    from vllm.v1.attention.backends.mla import indexer

    root = Path(vllm.__file__).resolve().parent
    hashes = verify_sources(root, expected)
    config = get_current_vllm_config() if config is None else config
    if not eligible_config(config):
        raise RuntimeError("task3 varlen requires V4/FP8 indexer, B12X, TP1/DP4, EP-off, DCP/PCP1, DSpark K3 without adaptive verification")

    def platform_enabled() -> bool:
        p = indexer.current_platform
        return p.is_cuda() and p.is_device_capability_family(120) and indexer.has_deep_gemm()

    if not platform_enabled():
        raise RuntimeError("task3 varlen requires SM120 and DeepGEMM")
    # A K3 step must stay flattened; do not bypass the native next_n gate.
    if indexer._supports_native_decode(4):
        raise RuntimeError("native next_n=4 dispatch changed; re-review before use")

    previous = getattr(indexer, "_task3_sm120_varlen_overlay_state", None)
    if previous is not None:
        if previous["profile"] != profile_name:
            raise RuntimeError("a different task3 varlen profile is already installed")
        return {**previous, "already_installed": True}
    cls = getattr(indexer, BUILDER)
    original_build = cls.build
    original_capability = indexer._supports_varlen_paged_mqa_logits
    source_path = root / INDEXER
    for function in (original_build, original_capability):
        if hasattr(function, "__wrapped__") or Path(function.__code__.co_filename).resolve() != source_path:
            raise RuntimeError("existing indexer runtime wrapper must be reviewed before stacking")

    patched = compile_patched_build(source_path.read_text(), original_build, str(source_path) + ":task3-overlay")
    wrapped = make_build_wrapper(original_build, patched, platform_enabled)

    @functools.wraps(original_capability)
    def supports_varlen() -> bool:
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
    # Both callable objects are prepared before changing module state.
    cls.build = wrapped
    indexer._supports_varlen_paged_mqa_logits = supports_varlen
    state = {
        "installed": True, "already_installed": False, "profile": profile_name,
        "mechanism": "SM120 existing varlen next_n=1, adjacent owner pairing",
        "configuration": "B12X TP1 DP4 EP-off DSpark K3",
        "source_hashes": hashes, "gpu_correctness_validated": False,
        "performance_validated": False,
    }
    indexer._task3_sm120_varlen_overlay_state = state
    return state


def validate_worker_hook(worker: Any) -> dict[str, Any]:
    """Reject late installation after model load or metadata/graph construction."""
    runner = getattr(worker, "model_runner", None)
    device = getattr(worker, "device", None)
    if runner is None or getattr(device, "type", None) != "cuda":
        raise RuntimeError("task3 varlen hook requires the initialized CUDA worker")
    if getattr(worker, "vllm_config", None) is None:
        raise RuntimeError("task3 varlen hook requires the worker configuration")
    if getattr(runner, "model", None) is not None or getattr(runner, "model_state", None) is not None:
        raise RuntimeError("task3 varlen hook must run before model loading")
    if getattr(runner, "attn_groups", None) or getattr(runner, "cudagraph_manager", None) is not None:
        raise RuntimeError("task3 varlen hook must run before metadata builders and graph capture")
    return {
        "phase": "post_device_init_pre_model_load",
        "runner": type(runner).__module__ + "." + type(runner).__qualname__,
        "rank": getattr(worker, "rank", None),
    }


def install_worker_profile(worker: Any, profile_name: str, expected: dict[str, str]) -> dict[str, Any]:
    lifecycle = validate_worker_hook(worker)
    state = install_profile(profile_name, expected, worker.vllm_config)
    return {**state, "worker_hook": lifecycle}
