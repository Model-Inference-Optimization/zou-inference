"""Opt-in DBO token-map alignment for the pinned task3 nightly runtime.

Independent of positions/slot staging. Importing this module is inert. Each
lane owns one persistent int32 buffer. The pinned attention builder reuses one
token map across KV groups; reject differing map views instead of silently
replacing distinct values. No host readback, CUDA initialization, or allocation
occurs in prepare.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from functools import wraps
from hashlib import sha256
from pathlib import Path
import os

FLAG = "TASK3_DBO_ALIGN_TOKEN_MAPS"
SOURCE = "v1/worker/gpu/ubatch_utils.py"
SOURCE_SHA256 = "840dd480c54e18549bcc07e8b7efcf45092640c6457e44166abf9b53405c699b"
_TORCH = None


def capacity_for(config):
    scheduler = config.scheduler_config
    maximum = max(
        int(scheduler.max_num_batched_tokens),
        int(getattr(scheduler, "max_num_scheduled_tokens", 0) or 0),
        int(getattr(config.compilation_config, "max_cudagraph_capture_size", 0) or 0),
    )
    if maximum <= 0:
        raise RuntimeError("DBO token-map capacity must be positive")
    return ((maximum + 15) // 16) * 16


def allocate_lane_buffers(runner):
    lanes = int(runner.num_ubatches)
    if lanes <= 0:
        raise RuntimeError("DBO token-map staging requires at least one lane")
    capacity = capacity_for(runner.vllm_config)
    runner._task3_dbo_aligned_token_maps = [
        _TORCH.empty(capacity, dtype=_TORCH.int32, device=runner.device)
        for _ in range(lanes)
    ]
    pointers = [value.data_ptr() for value in runner._task3_dbo_aligned_token_maps]
    if any(pointer % 64 for pointer in pointers) or len(set(pointers)) != lanes:
        raise RuntimeError("DBO token-map buffers must be distinct and 64-byte aligned")
    runner._task3_dbo_token_map_bytes = lanes * capacity * 4


def _children(value):
    if isinstance(value, dict):
        return value.items()
    if isinstance(value, (list, tuple)):
        return enumerate(value)
    if is_dataclass(value) and not isinstance(value, type):
        return ((field.name, getattr(value, field.name)) for field in fields(value))
    return ()


def _collect_maps(metadata):
    result = []
    visited = set()

    def visit(value):
        if id(value) in visited:
            return
        visited.add(id(value))
        for key, item in _children(value):
            if key == "token_to_req_indices":
                if item is not None:
                    result.append(item)
            else:
                visit(item)

    visit(metadata)
    return result


def _view_signature(source, device):
    if not isinstance(source, _TORCH.Tensor):
        raise RuntimeError("DBO token_to_req_indices must be a tensor")
    if source.ndim != 1 or source.dtype != _TORCH.int32 or source.device != device:
        raise RuntimeError("DBO token_to_req_indices must be a local 1D int32 tensor")
    return (source.data_ptr(), source.numel(), source.stride())


def align_metadata_token_maps(runner, lane, metadata):
    """Copy once per lane; preserve every mapping value and metadata field."""
    if not 0 <= lane < len(runner._task3_dbo_aligned_token_maps):
        raise RuntimeError("DBO token-map lane is outside allocated buffers")
    sources = _collect_maps(metadata)
    if not sources:
        # Non-compressor metadata and None maps have no alignment requirement.
        return metadata
    source = sources[0]
    signature = _view_signature(source, runner.device)
    for other in sources[1:]:
        if _view_signature(other, runner.device) != signature:
            raise RuntimeError(
                "DBO metadata exposes distinct token-map views; "
                "one lane buffer must not merge different values or lengths"
            )
    target = runner._task3_dbo_aligned_token_maps[lane]
    if source.numel() > target.numel():
        raise RuntimeError("DBO token_to_req_indices exceeds staging capacity")
    staged = target[:source.numel()]
    staged.copy_(source)
    if staged.data_ptr() % 64:
        raise RuntimeError("DBO staged token_to_req_indices is not 64-byte aligned")

    memo = {}

    def rewrite(value):
        if id(value) in memo:
            return memo[id(value)]
        children = list(_children(value))
        if not children:
            return value
        changed = {}
        for key, item in children:
            rewritten = staged if key == "token_to_req_indices" and item is not None else rewrite(item)
            if rewritten is not item:
                changed[key] = rewritten
        if not changed:
            memo[id(value)] = value
            return value
        if isinstance(value, dict):
            result = dict(value)
            result.update(changed)
        elif isinstance(value, list):
            result = list(value)
            for key, item in changed.items():
                result[key] = item
        elif isinstance(value, tuple):
            items = [changed.get(key, item) for key, item in enumerate(value)]
            result = type(value)(*items) if hasattr(value, "_fields") else tuple(items)
        else:
            result = replace(value, **changed)
        memo[id(value)] = result
        return result

    return rewrite(metadata)


def wrap_prepare(original):
    @wraps(original)
    def prepare(self, *args, **kwargs):
        state = original(self, *args, **kwargs)
        if len(state.forward_contexts) != self.num_ubatches:
            raise RuntimeError("DBO forward contexts disagree with allocated lanes")
        for lane, context in enumerate(state.forward_contexts):
            context.attn_metadata = align_metadata_token_maps(
                self, lane, context.attn_metadata
            )
        return state
    prepare._task3_dbo_token_map_alignment = True
    return prepare


def install():
    """Compose after the positions/slots overlay; disabled unless opted in."""
    global _TORCH
    if os.environ.get(FLAG) != "1":
        return {"installed": False, "reason": "opt-in flag not set"}
    import torch
    from vllm.v1.worker.gpu import ubatch_utils as ub
    if sha256(Path(ub.__file__).read_bytes()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("Nightly DBO source changed; rebase token-map overlay")
    if getattr(ub.UBatchRunner.prepare, "_task3_dbo_token_map_alignment", False):
        return {"installed": True, "already_installed": True}
    _TORCH = torch
    original_init = ub.UBatchRunner.__init__

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        allocate_lane_buffers(self)
        from vllm.logger import init_logger
        init_logger(__name__).info(
            "task3 DBO token-map staging: lanes=%d bytes=%d ptr_mod64=%s",
            self.num_ubatches, self._task3_dbo_token_map_bytes,
            [value.data_ptr() % 64 for value in self._task3_dbo_aligned_token_maps],
        )

    ub.UBatchRunner.__init__ = init
    ub.UBatchRunner.prepare = wrap_prepare(ub.UBatchRunner.prepare)
    return {
        "installed": True, "already_installed": False, "flag": FLAG,
        "ubatch_source_sha256": SOURCE_SHA256, "alignment_bytes": 64,
        "copied_inputs": "token_to_req_indices once per lane per prepare",
        "changes_slicing_or_token_values": False,
        "position_slot_overlay_modified": False,
    }
