"""Task3 startup-only driver residency and actual sparse-prefill warmup.

Import is inert. Install before Worker._compile_or_warm_up_model. No runtime
DBO changes: work runs a process-local prelude before upstream model forwards
and graph capture. Only the current device's already-compiled Triton cache
entries are initialized; no pending future is silently ignored.
"""
from __future__ import annotations
import functools
import gc
import os
from pathlib import Path
from hashlib import sha256

_INSTALLED = False
EXPECTED = {
    "v1/worker/gpu_worker.py": "df796198fbfc1576d6c8c647ba875b7f1bca3e70a9c5a09cbc45f733f84512e4",
    "models/deepseek_v4/common/ops/cache_utils.py": "7b768172a005067991bda450bad81911adc706bb7ecb77945abcdc99fd2818c6",
}

def cache_kernels(objects, jit_class, compiled_class, device):
    unique = {}
    for obj in objects:
        if not isinstance(obj, jit_class):
            continue
        cache = obj.device_caches.get(device)
        if cache is None:
            continue
        for item in list(cache[0].values()):
            if not isinstance(item, compiled_class):
                raise RuntimeError("Triton startup cache still has an unresolved compilation")
            unique[id(item)] = item
    return list(unique.values())

def load_handles(kernels):
    initialized = 0
    for kernel in kernels:
        if kernel.module is None:
            kernel._init_handles()
            initialized += 1
        if kernel.module is None:
            raise RuntimeError("Triton module initialization did not create a handle")
    return initialized

def topk_cases(keys, strides):
    cases = set()
    for key in keys:
        for stride in {key.block_table_stride, *strides}:
            if stride <= 0 or key.topk <= 0 or key.block_size <= 0:
                raise ValueError("Invalid sparse-prefill warmup dimensions")
            cases.add((key.topk, key.block_size, stride))
    return sorted(cases)

def warmup_sparse_prefill(worker):
    import torch
    from vllm.models.deepseek_v4.common.ops import cache_utils
    config = worker.vllm_config
    hf = config.model_config.hf_config
    if getattr(hf, "model_type", None) != "deepseek_v4":
        raise RuntimeError("task3 prefill preload is scoped to DeepSeek V4")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prefill preload must precede graph capture")
    owner = cache_utils._COMPUTE_GLOBAL_TOPK_INDICES_AND_LENS_KERNEL
    runner = worker.model_runner
    tables = runner.block_tables.input_block_tables
    cases = topk_cases(owner.get_warmup_keys(config), {table.stride(0) for table in tables})
    if not cases:
        raise RuntimeError("No sparse-prefill variants were selected")
    with torch.inference_mode(), torch.cuda.device(worker.device):
        torch.cuda.synchronize(worker.device)
        for width, block_size, stride in cases:
            # Both valid mapping and padding masking; no real KV cache is touched.
            topk = torch.full((2, width), -1, dtype=torch.int32, device=worker.device)
            topk[:, 0] = 1
            mapping = torch.zeros(2, dtype=torch.int32, device=worker.device)
            table = torch.full((1, stride), 3, dtype=torch.int32, device=worker.device)
            valid = torch.tensor([True, False], dtype=torch.bool, device=worker.device)
            output, lens = cache_utils.compute_global_topk_indices_and_lens(
                topk, mapping, table, block_size, valid)
            expected = torch.full_like(topk, -1)
            expected[:, 0] = 3 * block_size + 1
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            torch.testing.assert_close(lens, torch.tensor([1, 0], dtype=torch.int32, device=worker.device), rtol=0, atol=0)
        torch.cuda.synchronize(worker.device)
    return cases

def preload(worker):
    import torch
    from triton.runtime.jit import JITFunction
    from triton.compiler.compiler import CompiledKernel
    from vllm.logger import init_logger
    cases = warmup_sparse_prefill(worker)
    with torch.cuda.device(worker.device):
        device = torch.cuda.current_device()
        kernels = cache_kernels(gc.get_objects(), JITFunction, CompiledKernel, device)
        loaded = load_handles(kernels)
        # Keep current-device module owners live for the worker lifetime.
        worker._task3_resident_triton_kernels = kernels
        torch.cuda.synchronize(worker.device)
    state = {"topk_cases": cases, "compiled_handles": len(kernels),
             "newly_loaded_handles": loaded, "device": device,
             "known_topk_numerics_passed": True, "full_model_validated": False}
    worker._task3_prefill_preload_state = state
    init_logger(__name__).info("task3 startup prefill module residency: %s", state)
    return state

def startup_prelude(worker, original, local_preload, deep_gemm, b12x, synchronize):
    # Native process_local_only exits before mixed full-model forwards.
    original(worker, process_local_only=True)
    local_preload(worker)
    deep_gemm(worker.get_model(), worker.scheduler_config.max_num_batched_tokens)
    b12x(worker, list(worker.vllm_config.compilation_config.cudagraph_capture_sizes or []))
    synchronize(worker.device)
    # Include newly compiled local GEMM/MoE Triton entries in residency.
    local_preload(worker)

def install():
    global _INSTALLED
    if os.environ.get("TASK3_DBO_PREFILL_PRELOAD") != "1":
        raise RuntimeError("Explicit TASK3_DBO_PREFILL_PRELOAD=1 required")
    if _INSTALLED:
        return {"installed": True, "already_installed": True}
    import vllm
    from vllm.v1.worker import gpu_worker
    root = Path(vllm.__file__).resolve().parent
    for relative, expected in EXPECTED.items():
        actual = sha256((root / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Prefill preload source drift: {relative}: {actual}")
    original = gpu_worker.kernel_warmup
    @functools.wraps(original)
    def wrapped(worker, *args, **kwargs):
        if not kwargs.get("process_local_only", False):
            import torch
            from vllm.model_executor.warmup.deep_gemm_warmup import deep_gemm_warmup
            from vllm.model_executor.warmup.b12x_warmup import b12x_warmup
            from vllm.logger import init_logger
            log = init_logger(__name__)
            log.info("task3 pre-collective module preload starting")
            startup_prelude(worker, original, preload, deep_gemm_warmup,
                            b12x_warmup, torch.cuda.synchronize)
            log.info("task3 pre-collective module preload completed; entering upstream model warmup")
        return original(worker, *args, **kwargs)
    gpu_worker.kernel_warmup = wrapped
    _INSTALLED = True
    return {"installed": True, "entry": "gpu_worker.kernel_warmup process-local prelude", "sources": EXPECTED}
