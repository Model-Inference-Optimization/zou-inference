"""Task3-only adaptive DSpark SM120 overlay. Import is inert; call install().

Mechanisms ported from yhfgyyf/vllm-deepseek-v4-sm89 e9bb00a2:
SM120 device-ragged indexer metadata, capture-time scatter bounds, and FULL
mixed attention thresholds. No shared installation or kernel is modified.
"""
from __future__ import annotations

import ast
from contextvars import ContextVar
from dataclasses import replace
from functools import wraps
from hashlib import sha256
import inspect
import os
from pathlib import Path
import sys
import textwrap

SOURCE_HASHES = {
    "v1/attention/backends/mla/indexer.py": "aabcb7f2e78b1136072edc87223b0d6e3bbd359b91dda5e1d0c86cba22f98f0e",
    "models/deepseek_v4/nvidia/flashinfer_sparse.py": "f9add43cb828118e141db6b925d7f756524226cd91ede0ab6fe26b1b1c78b1de",
    "v1/attention/ops/metadata.py": "5d7c9d8729bc2f1170a52e3f73859b820d8d11856ca2932a72d96c10c1b472a4",
    "v1/worker/gpu/spec_decode/dspark/speculator.py": "97bcfaa655c6d4a5ecdfb17ab87b80547e8216b9d15a91c341798ebbb558f146",
    "models/deepseek_v4/nvidia/dspark.py": "0d1a55c7a188e7ed61f3369def82873a8660ad6e6d576392032f36cfe4510f85",
    "v1/worker/gpu/spec_decode/adaptive_verification.py": "d91b0b67474b17e2c2b579291182d70a26b3573ecc4b0756f1bb3018d936c3a6",
    "v1/worker/gpu/ubatch_utils.py": "995238da91dcb34ff7a0ad5ac5883f2bb4b5d6edddaa6bed8d0f1966166378c4",
}
_installed = False
_dbo_installed = False
_full_request_cover: ContextVar[bool] = ContextVar("task3_adaptive_full_cover", default=False)


def _replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"adaptive_sm120 source anchor mismatch: {old[:90]!r}")
    return source.replace(old, new, 1)


def rewrite_indexer_build(source: str) -> str:
    """Pure transform, separately CPU-verifiable before any module mutation."""
    source = textwrap.dedent(source)
    source = _replace_once(
        source, "decode_threshold=self.decode_threshold,",
        "decode_threshold=self._task3_decode_threshold(num_tokens),",
    )
    source = _replace_once(
        source,
        "        next_n = 1 + self.num_speculative_tokens\n        # The kernel sees max_decode_len",
        "        next_n = 1 + self.num_speculative_tokens\n"
        "        if self._task3_adaptive_active:\n"
        "            max_decode_len = (self.decode_threshold\n"
        "                if self._task3_adaptive_full_mixed else next_n)\n"
        "            write_is_uniform = False\n"
        "        # The kernel sees max_decode_len",
    )
    ast.parse(source)
    return source


def _adaptive_requested(config) -> bool:
    spec = config.speculative_config
    return bool(spec and spec.enable_adaptive_verification)


def _validate_scope(config) -> None:
    if not _adaptive_requested(config):
        return
    p = config.parallel_config
    model = config.model_config
    model_type = getattr(model.hf_config, "model_type", None)
    method = getattr(config.speculative_config, "method", None)
    if model_type != "deepseek_v4" or method != "dspark":
        raise ValueError("task3 adaptive overlay supports official deepseek_v4 + dspark only")
    if any(getattr(p, k, 1) != 1 for k in (
        "tensor_parallel_size", "pipeline_parallel_size",
        "decode_context_parallel_size", "prefill_context_parallel_size",
    )):
        raise ValueError("task3 adaptive overlay requires TP1/PP1/DCP1/PCP1 (DP/EP allowed)")
    if not config.compilation_config.cudagraph_mode.has_full_cudagraphs():
        raise ValueError("task3 adaptive overlay requires a FULL graph decode route")
    if getattr(p, "use_ubatching", False) and not _dbo_installed:
        raise ValueError("adaptive+DBO requires enable_dbo=True / TASK3_ADAPTIVE_DBO_BOUNDARIES=1")


def _sm120(indexer) -> bool:
    return bool(indexer.current_platform.is_cuda()
                and indexer.current_platform.is_device_capability_family(120)
                and indexer.has_deep_gemm())


def _mixed_capacity(config, mode) -> int | None:
    if _adaptive_requested(config) and config.compilation_config.cudagraph_mode.mixed_mode() == mode.FULL:
        return config.scheduler_config.max_num_batched_tokens
    return None


def verify_fingerprints(root: Path, *, include_dbo: bool = False) -> dict[str, str]:
    result = {}
    for name, expected in SOURCE_HASHES.items():
        if name.endswith("ubatch_utils.py") and not include_dbo:
            continue
        if not expected:
            continue
        actual = sha256((root / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"adaptive_sm120 dependency changed: {name}: {actual}; expected {expected}")
        result[name] = actual
    return result


def install(*, enable_dbo: bool = False) -> dict[str, str]:
    """Install explicitly. Does not enable adaptive or DBO in the config."""
    global _installed
    import vllm
    root = Path(vllm.__file__).resolve().parent
    checked = verify_fingerprints(root, include_dbo=enable_dbo)
    from vllm.v1.attention.backends.mla import indexer
    from vllm.models.deepseek_v4.nvidia import flashinfer_sparse as sparse
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.attention.backend import AttentionCGSupport

    if not _installed:
        Base = indexer.DeepseekV32IndexerMetadataBuilder
        source = rewrite_indexer_build(inspect.getsource(Base.build))
        staged = {}
        exec(compile(source, str(Path(__file__)), "exec", dont_inherit=True), indexer.__dict__, staged)
        transformed_build = staged["build"]

        class Task3DeepseekV4SM120IndexerMetadataBuilder(Base):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                _validate_scope(self.vllm_config)
                self._task3_adaptive_active = _adaptive_requested(self.vllm_config) and _sm120(indexer)
                self._task3_adaptive_full_mixed = False
                if _adaptive_requested(self.vllm_config) and not self._task3_adaptive_active:
                    raise ValueError("task3 adaptive overlay requires CUDA SM120 and DeepGEMM")
                if self._task3_adaptive_active:
                    self.use_flattening = False
                    self.supports_varlen = True
                    capacity = _mixed_capacity(self.vllm_config, CUDAGraphMode)
                    self._task3_adaptive_full_mixed = capacity is not None
                    if capacity is not None:
                        self.decode_threshold = capacity
                    print(f"[task3-adaptive] SM120 indexer varlen=True full_mixed={self._task3_adaptive_full_mixed} threshold={self.decode_threshold}", file=sys.stderr, flush=True)

            @classmethod
            def get_cudagraph_support(cls, config, kv_cache_spec):
                if _adaptive_requested(config) and _sm120(indexer):
                    return AttentionCGSupport.ALWAYS
                return Base.get_cudagraph_support(config, kv_cache_spec)

            def _task3_decode_threshold(self, num_tokens):
                if self._task3_adaptive_full_mixed:
                    limit = self.vllm_config.compilation_config.max_cudagraph_capture_size or 0
                    if num_tokens > limit:
                        return self.num_speculative_tokens + 1
                return self.decode_threshold

            build = transformed_build

        backend = indexer.DeepseekV4IndexerBackend
        original_builder = backend.get_builder_cls
        original_capability = backend.__dict__["supports_device_cpu_query_lens_mismatch"].__func__

        def builder_for_class(cls):
            return Task3DeepseekV4SM120IndexerMetadataBuilder if cls is backend else original_builder()

        def capability_for_class(cls):
            return (cls is backend and _sm120(indexer)) or original_capability(cls)

        # All source transforms and fingerprints have passed before mutation.
        backend.get_builder_cls = classmethod(builder_for_class)
        backend.supports_device_cpu_query_lens_mismatch = classmethod(capability_for_class)
        indexer.Task3DeepseekV4SM120IndexerMetadataBuilder = Task3DeepseekV4SM120IndexerMetadataBuilder

        for cls, attr in (
            (sparse.DeepseekV4FlashInferSparseMLAMetadataBuilder, "reorder_batch_threshold"),
            (sparse.DeepseekSparseSWAFlashInferMetadataBuilder, "decode_threshold"),
        ):
            original_init = cls.__init__
            def wrap_init(original, target_attr):
                @wraps(original)
                def init(self, *args, **kwargs):
                    original(self, *args, **kwargs)
                    if _adaptive_requested(self.vllm_config) and _sm120(indexer):
                        _validate_scope(self.vllm_config)
                        capacity = _mixed_capacity(self.vllm_config, CUDAGraphMode)
                        if capacity is not None:
                            setattr(self, target_attr, capacity)
                return init
            cls.__init__ = wrap_init(original_init, attr)
        _installed = True
        print("[task3-adaptive] installed source-pinned SM120 ragged metadata overlay", file=sys.stderr, flush=True)
    if enable_dbo:
        install_dbo_boundaries()
    return checked


def _device_window_lengths(input_batch, token_start, token_stop, seq_out):
    """No host copy: every request owns its intersection with the token window."""
    import torch
    starts = input_batch.query_start_loc[:-1]
    ends = input_batch.query_start_loc[1:]
    right_removed = (ends - token_stop).clamp(min=0)
    torch.sub(input_batch.seq_lens, right_removed, out=seq_out)
    live = ends.clamp(max=token_stop) > starts.clamp(min=token_start)
    seq_out.masked_fill_(~live, 0)
    return seq_out


def install_dbo_boundaries() -> None:
    """FULL uses static all-request coverage; eager uses exact host boundaries."""
    global _dbo_installed
    if _dbo_installed:
        return
    from vllm.v1.worker.gpu import ubatch_utils as ub
    from vllm.config.compilation import CUDAGraphMode
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    import numpy as np

    original_prepare = ub.UBatchRunner.prepare
    original_slices = ub.create_ubatch_slices
    original_slice = ub._slice_input_batch

    @wraps(original_slices)
    def create_slices(input_batch, num_ubatches):
        slices = original_slices(input_batch, num_ubatches)
        if not _full_request_cover.get():
            return slices
        return [ub.UBatchSlice(slice(0, input_batch.num_reqs_after_padding), s.token_slice) for s in slices]

    @wraps(original_slice)
    def slice_batch(input_batch, ubatch_slice, query_start_loc_buf, seq_lens_buf,
                    dcp_local_seq_lens_buf=None, **kwargs):
        result = original_slice(input_batch, ubatch_slice, query_start_loc_buf,
                                seq_lens_buf, dcp_local_seq_lens_buf, **kwargs)
        if not _full_request_cover.get():
            return result
        if kwargs.get("dcp_size", 1) != 1:
            raise ValueError("task3 adaptive DBO full-cover route requires DCP1")
        # The original helper only truncates the last request's seq_len. With
        # all-request coverage, the live boundary request can be any request.
        _device_window_lengths(input_batch, ubatch_slice.token_slice.start,
                               ubatch_slice.token_slice.stop, result.seq_lens)
        # Keep a genuine CPU upper bound; placeholder CPU query boundaries
        # cannot safely subtract per-request truncation decided on device.
        return replace(result, seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound.clone())

    @wraps(original_prepare)
    def prepare(self, input_batch, block_tables, slot_mappings,
                cg_mode=CUDAGraphMode.NONE, for_capture=False):
        if not _adaptive_requested(self.vllm_config):
            return original_prepare(self, input_batch, block_tables, slot_mappings, cg_mode, for_capture)
        _validate_scope(self.vllm_config)
        full = cg_mode == CUDAGraphMode.FULL
        if not full:
            # Mixed/eager prefills retain bounded chunking. This copy affects
            # only the local forward view, never the whole-batch sampler.
            with gpu_sync_allowed():
                exact = input_batch.query_start_loc.detach().cpu().numpy().copy()
            input_batch = replace(input_batch, query_start_loc_np=exact,
                                  num_scheduled_tokens=np.diff(exact)[:input_batch.num_reqs])
        token = _full_request_cover.set(full)
        try:
            return original_prepare(self, input_batch, block_tables, slot_mappings, cg_mode, for_capture)
        finally:
            _full_request_cover.reset(token)

    ub.create_ubatch_slices = create_slices
    ub._slice_input_batch = slice_batch
    ub.UBatchRunner.prepare = prepare
    _dbo_installed = True
    print("[task3-adaptive] DBO boundaries: FULL static all-request coverage; eager exact local host boundaries", file=sys.stderr, flush=True)


def install_from_env() -> None:
    if os.environ.get("TASK3_ADAPTIVE_SM120") == "1":
        install(enable_dbo=os.environ.get("TASK3_ADAPTIVE_DBO_BOUNDARIES") == "1")
