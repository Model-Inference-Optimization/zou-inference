# SPDX-License-Identifier: Apache-2.0
"""Task3-only persistent 64-byte-aligned DBO positions and slot mappings.

Install before adaptive_sm120.install(enable_dbo=True). Import is inert. Buffers
are allocated once per UBatchRunner, then copied once per lane in prepare(), so
both eager execution and FULL graph replay see fresh, stable-address inputs.
No per-layer cloning, KV-write omission, or shared-source editing is performed.
"""
from __future__ import annotations

import ast
from dataclasses import replace
from functools import wraps
from hashlib import sha256
import inspect
import linecache
from pathlib import Path
import textwrap
from weakref import WeakValueDictionary

SOURCE_SHA256 = "995238da91dcb34ff7a0ad5ac5883f2bb4b5d6edddaa6bed8d0f1966166378c4"
_torch = None
_owners = WeakValueDictionary()
_installed = False


def source_key(positions):
    return (str(positions.device), positions.data_ptr(), str(positions.dtype),
            tuple(positions.shape), tuple(positions.stride()))


def allocate_lane_buffers(runner):
    config = runner.vllm_config
    if getattr(config.model_config.hf_config, "model_type", None) != "deepseek_v4":
        raise ValueError("aligned DBO inputs are scoped to official DeepSeek V4")
    if getattr(runner.model_state, "rope_state", None) is not None:
        raise ValueError("aligned DBO inputs require the audited 1D positions path")
    if any(getattr(config.parallel_config, key, 1) != 1 for key in (
        "tensor_parallel_size", "pipeline_parallel_size",
        "decode_context_parallel_size", "prefill_context_parallel_size",
    )):
        raise ValueError("aligned DBO inputs require TP1/PP1/DCP1/PCP1")
    maximum = max(config.scheduler_config.max_num_batched_tokens,
                  config.compilation_config.max_cudagraph_capture_size or 0)
    capacity = ((maximum + 7) // 8) * 8
    groups = len(runner.kv_cache_config.kv_cache_groups)
    runner._task3_positions = [_torch.empty(capacity, dtype=_torch.int64, device=runner.device)
                               for _ in range(runner.num_ubatches)]
    runner._task3_slots = [_torch.empty((groups, capacity), dtype=_torch.int64, device=runner.device)
                           for _ in range(runner.num_ubatches)]
    runner._task3_position_views = {}
    runner._task3_position_source = None
    for position, slot in zip(runner._task3_positions, runner._task3_slots, strict=True):
        if position.data_ptr() % 64 or slot.data_ptr() % 64 or (slot.stride()[0] * slot.element_size()) % 64:
            raise RuntimeError("allocated DBO storage does not meet 64-byte alignment")


def prepare_source(runner, input_batch):
    positions = input_batch.positions
    if positions.ndim != 1 or positions.dtype != _torch.int64:
        raise ValueError("DBO positions must remain 1D int64")
    if positions.device != runner.device or positions.shape[0] > runner._task3_positions[0].shape[0]:
        raise ValueError("DBO positions exceed the preallocated device/capacity")
    previous = runner._task3_position_source
    if previous is not None and _owners.get(previous) is runner:
        del _owners[previous]
    key = source_key(positions)
    owner = _owners.get(key)
    if owner is not None and owner is not runner:
        raise RuntimeError("two DBO runners share an ambiguous position source")
    _owners[key] = runner
    runner._task3_position_source = key
    runner._task3_position_views.clear()


def align_lane_input(runner, lane, input_batch, token_slice):
    source = input_batch.positions
    count = source.shape[0]
    target = runner._task3_positions[lane][:count]
    target.copy_(source)
    runner._task3_position_views[(token_slice.start, token_slice.stop, token_slice.step)] = target
    return replace(input_batch, positions=target)


def align_lane_slots(runner, lane, source):
    target = runner._task3_slots[lane]
    if (source.ndim != 2 or source.dtype != _torch.int64 or source.device != target.device
            or source.shape[0] != target.shape[0] or source.shape[1] > target.shape[1]):
        raise ValueError("DBO slot mappings do not match the preallocated KV groups/capacity")
    view = target[:, :source.shape[1]]
    view.copy_(source)
    return view


def slice_aligned_model_inputs(original, model_inputs, token_slice):
    positions = model_inputs["positions"]
    runner = _owners.get(source_key(positions))
    if runner is None:
        raise RuntimeError("DBO model positions were not staged by prepare()")
    key = (token_slice.start, token_slice.stop, token_slice.step)
    if key not in runner._task3_position_views:
        raise RuntimeError("DBO model token slice differs from the prepared lane")
    result = original(model_inputs, token_slice)
    result["positions"] = runner._task3_position_views[key]
    return result


def rewrite_prepare(source):
    source = textwrap.dedent(source)
    replacements = [
        ("    ubatch_slices = create_ubatch_slices(input_batch, self.num_ubatches)",
         "    _task3_alignment_prepare_source(self, input_batch)\n"
         "    ubatch_slices = create_ubatch_slices(input_batch, self.num_ubatches)"),
        ("        ubatch_slot_mappings = slot_mappings[:, ubatch_slice.token_slice]",
         "        ubatch = _task3_alignment_lane_input(self, i, ubatch, ubatch_slice.token_slice)\n"
         "        ubatch_slot_mappings = _task3_alignment_lane_slots(\n"
         "            self, i, slot_mappings[:, ubatch_slice.token_slice])"),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError("aligned DBO prepare source anchor mismatch")
        source = source.replace(old, new, 1)
    ast.parse(source)
    return source


def install():
    global _installed, _torch
    import torch
    from vllm.v1.worker.gpu import ubatch_utils as ub
    actual = sha256(Path(ub.__file__).read_bytes()).hexdigest()
    if actual != SOURCE_SHA256:
        raise RuntimeError(f"aligned DBO input source changed: {actual}")
    if _installed:
        return {"ubatch_utils": actual}
    current = ub.UBatchRunner.prepare
    if inspect.unwrap(current) is not current or current.__module__ != ub.__name__:
        raise RuntimeError("install aligned DBO inputs BEFORE adaptive DBO boundaries")
    original_init = ub.UBatchRunner.__init__
    original_slice = ub.slice_model_inputs
    source = "from __future__ import annotations\n" + rewrite_prepare(inspect.getsource(current))
    filename = str(Path(__file__).with_name("<aligned_ubatch_prepare>"))
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    staged = {}
    exec(compile(source, filename, "exec", dont_inherit=True), ub.__dict__, staged)
    _torch = torch

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        allocate_lane_buffers(self)

    @wraps(original_slice)
    def sliced(model_inputs, token_slice):
        return slice_aligned_model_inputs(original_slice, model_inputs, token_slice)

    ub._task3_alignment_prepare_source = prepare_source
    ub._task3_alignment_lane_input = align_lane_input
    ub._task3_alignment_lane_slots = align_lane_slots
    ub.UBatchRunner.__init__ = init
    ub.UBatchRunner.prepare = staged["prepare"]
    ub.slice_model_inputs = sliced
    _installed = True
    return {"ubatch_utils": actual, "overlay_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
