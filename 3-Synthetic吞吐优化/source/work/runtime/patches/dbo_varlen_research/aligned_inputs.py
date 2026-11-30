"""Pinned nightly DBO input staging; import is inert, no installed files edited.

Retains native request-boundary K3 splits and qsl/seq_len rebasing. Only positions
and slot mappings are copied, once per microbatch before metadata construction,
into stable 64-byte-aligned storage required by DeepSeek V4 CuTe compressors.
"""
from __future__ import annotations
import ast
import __future__
from dataclasses import replace
from functools import wraps
from hashlib import sha256
import inspect
import linecache
from pathlib import Path

SOURCE = "v1/worker/gpu/ubatch_utils.py"
SOURCE_SHA256 = "840dd480c54e18549bcc07e8b7efcf45092640c6457e44166abf9b53405c699b"
_TORCH = None
_INSTALLED = False


def capacity_for(config):
    scheduler = config.scheduler_config
    maximum = max(int(scheduler.max_num_batched_tokens),
                  int(getattr(scheduler, "max_num_scheduled_tokens", 0) or 0),
                  int(getattr(config.compilation_config, "max_cudagraph_capture_size", 0) or 0))
    return ((maximum + 7) // 8) * 8


def validate_builder_isolation(runner):
    names = ("decode_lens_buffer", "decode_seq_lens_buffer", "decode_indices_buffer",
             "per_req_decode_lens_buffer", "expanded_block_table_buffer", "scheduler_metadata_buffer")
    checked = 0
    for groups in runner.attn_groups:
        for group in groups:
            builders = group.metadata_builders
            if not builders or type(builders[0]).__name__ != "DeepseekV32IndexerMetadataBuilder":
                continue
            if len(builders) != runner.num_ubatches or len({id(b) for b in builders}) != len(builders):
                raise RuntimeError("DBO requires distinct indexer builders for each microbatch")
            for name in names:
                pointers = [getattr(builder, name).data_ptr() for builder in builders]
                if not all(pointers) or len(set(pointers)) != len(pointers):
                    raise RuntimeError(f"DBO indexer buffer aliases across microbatches: {name}")
            if not all(builder.supports_varlen for builder in builders):
                raise RuntimeError("DBO indexer builders were created before varlen installation")
            checked += 1
    if not checked:
        raise RuntimeError("No rank-local indexer metadata builder was found")
    return checked


def allocate_lane_buffers(runner):
    if runner.num_ubatches != 2:
        raise RuntimeError("This fixed K3 profile currently validates two microbatches")
    if getattr(runner.model_state, "rope_state", None) is not None:
        raise RuntimeError("DBO alignment requires the audited 1D positions path")
    capacity = capacity_for(runner.vllm_config)
    groups = len(runner.kv_cache_config.kv_cache_groups)
    runner._task3_dbo_positions = [_TORCH.empty(capacity, dtype=_TORCH.int64, device=runner.device)
                                 for _ in range(runner.num_ubatches)]
    runner._task3_dbo_slots = [_TORCH.empty((groups, capacity), dtype=_TORCH.int64, device=runner.device)
                             for _ in range(runner.num_ubatches)]
    runner._task3_dbo_slices = {}
    for position, slots in zip(runner._task3_dbo_positions, runner._task3_dbo_slots, strict=True):
        if (position.data_ptr() % 64 or slots.data_ptr() % 64
                or slots.stride(0) * slots.element_size() % 64):
            raise RuntimeError("DBO staging failed 64-byte base/row alignment")
    runner._task3_dbo_alignment_bytes = runner.num_ubatches * capacity * (1 + groups) * 8


def begin_prepare(runner, input_batch):
    positions = input_batch.positions
    if positions.ndim != 1 or positions.dtype != _TORCH.int64 or positions.device != runner.device:
        raise RuntimeError("DBO positions must be local 1D int64")
    if input_batch.num_tokens_after_padding > runner._task3_dbo_positions[0].numel():
        raise RuntimeError("DBO token count exceeds persistent staging capacity")
    runner._task3_dbo_slices.clear()


def align_lane_batch(runner, lane, batch, token_slice):
    source = batch.positions
    count = source.numel()
    if count != token_slice.stop - token_slice.start:
        raise RuntimeError("DBO slice position count differs from token ownership")
    target = runner._task3_dbo_positions[lane][:count]
    target.copy_(source)
    if target.data_ptr() % 64:
        raise RuntimeError("DBO positions ptr%64 must be zero")
    runner._task3_dbo_slices[lane] = (token_slice.start, token_slice.stop, token_slice.step)
    return replace(batch, positions=target)


def align_lane_slots(runner, lane, source):
    target = runner._task3_dbo_slots[lane]
    if (source.ndim != 2 or source.dtype != _TORCH.int64 or source.device != target.device
            or source.shape[0] != target.shape[0] or source.shape[1] > target.shape[1]):
        raise RuntimeError("DBO slot mapping shape/device exceeds staging")
    view = target[:, :source.shape[1]]
    view.copy_(source)
    return view


def slice_aligned_model_inputs(runner, lane, model_inputs, token_slice):
    key = (token_slice.start, token_slice.stop, token_slice.step)
    if runner._task3_dbo_slices.get(lane) != key:
        raise RuntimeError("DBO forward token slice differs from prepared metadata")
    # The original slicing still owns IDs, embeddings, positions layout and
    # intermediates. Replace only the position view already used by metadata.
    result = runner._task3_dbo_original_slice(model_inputs, token_slice)
    result["positions"] = runner._task3_dbo_positions[lane][:token_slice.stop-token_slice.start]
    return result


def transformed_methods(source):
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UBatchRunner")
    selected = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                and n.name in ("prepare", "begin_capturable_run")]
    if len(selected) != 2 or any(n.decorator_list for n in selected):
        raise RuntimeError("Nightly DBO method definitions changed")
    counts = {"batch":0, "slots":0, "slice":0}
    class Rewrite(ast.NodeTransformer):
        def visit_Assign(self, node):
            self.generic_visit(node)
            target = node.targets[0] if len(node.targets)==1 else None
            if isinstance(target,ast.Name) and target.id=="ubatch" and isinstance(node.value,ast.Call):
                if isinstance(node.value.func,ast.Name) and node.value.func.id=="_slice_input_batch":
                    counts["batch"] += 1
                    extra = ast.parse("ubatch = _task3_dbo_align_batch(self, i, ubatch, ubatch_slice.token_slice)").body[0]
                    return [node,ast.copy_location(extra,node)]
            if isinstance(target,ast.Name) and target.id=="ubatch_slot_mappings":
                if not isinstance(node.value,ast.Subscript):raise RuntimeError("Native slot slicing changed")
                counts["slots"] += 1
                node.value=ast.Call(func=ast.Name(id="_task3_dbo_align_slots",ctx=ast.Load()),
                                    args=[ast.Name(id="self",ctx=ast.Load()),ast.Name(id="i",ctx=ast.Load()),node.value],keywords=[])
            return node
        def visit_Call(self,node):
            self.generic_visit(node)
            if isinstance(node.func,ast.Name) and node.func.id=="slice_model_inputs":
                counts["slice"] += 1
                node.func=ast.Name(id="_task3_dbo_slice_model_inputs",ctx=ast.Load())
                node.args=[ast.Name(id="self",ctx=ast.Load()),ast.Attribute(value=ast.Name(id="ubatch_context",ctx=ast.Load()),attr="id",ctx=ast.Load()),*node.args]
            return node
    rewrite=Rewrite()
    for node in selected:
        rewrite.visit(node)
        if node.name=="prepare":
            offset=1 if isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) else 0
            node.body.insert(offset,ast.parse("_task3_dbo_begin_prepare(self, input_batch)").body[0])
    if counts != {"batch":1,"slots":1,"slice":1}:
        raise RuntimeError(f"Unexpected DBO rewrite counts: {counts}")
    return ast.fix_missing_locations(ast.Module(body=selected,type_ignores=[]))


def install():
    global _TORCH,_INSTALLED
    import torch
    from vllm.v1.worker.gpu import ubatch_utils as ub
    path=Path(ub.__file__).resolve()
    if sha256(path.read_bytes()).hexdigest()!=SOURCE_SHA256:
        raise RuntimeError("Nightly DBO source changed; rebase alignment overlay")
    if _INSTALLED:return {"installed":True,"already_installed":True}
    for function in (ub.UBatchRunner.prepare,ub.UBatchRunner.begin_capturable_run):
        if inspect.unwrap(function) is not function or Path(function.__code__.co_filename).resolve()!=path:
            raise RuntimeError("DBO methods are already patched; reviewed composition required")
    original_init=ub.UBatchRunner.__init__
    original_slice=ub.slice_model_inputs
    rewritten=transformed_methods(path.read_text())
    filename=str(Path(__file__).with_name("<nightly_aligned_dbo_methods>"))
    source=ast.unparse(rewritten)
    linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
    namespace=dict(ub.__dict__)
    namespace.update(_task3_dbo_begin_prepare=begin_prepare,
                     _task3_dbo_align_batch=align_lane_batch,
                     _task3_dbo_align_slots=align_lane_slots,
                     _task3_dbo_slice_model_inputs=slice_aligned_model_inputs)
    # Reparse the rendered source so traceback lines match linecache exactly.
    exec(compile(ast.parse(source),filename,"exec",flags=__future__.annotations.compiler_flag,dont_inherit=True),namespace)
    _TORCH=torch
    @wraps(original_init)
    def init(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        # The alignment fix is independent of the optional SM120 varlen
        # indexer overlay. Do not make a non-enabled experiment fail during
        # engine construction; the native builders remain untouched.
        checked = 0
        if __import__("os").environ.get("TASK3_SM120_VARLEN_INDEXER") == "1":
            checked = validate_builder_isolation(self)
        allocate_lane_buffers(self)
        self._task3_dbo_original_slice=original_slice
        from vllm.logger import init_logger
        init_logger(__name__).info("task3 DBO aligned inputs: lanes=%d bytes=%d isolated_indexer_groups=%d positions_ptr_mod64=%s slots_ptr_mod64=%s",self.num_ubatches,self._task3_dbo_alignment_bytes,checked,[x.data_ptr()%64 for x in self._task3_dbo_positions],[x.data_ptr()%64 for x in self._task3_dbo_slots])
    ub.UBatchRunner.__init__=init
    ub.UBatchRunner.prepare=namespace["prepare"]
    ub.UBatchRunner.begin_capturable_run=namespace["begin_capturable_run"]
    _INSTALLED=True
    return {"installed":True,"already_installed":False,"ubatch_source_sha256":SOURCE_SHA256,
            "copied_inputs":"positions+slot_mappings once per microbatch",
            "split_policy":"native uniform K3 request boundaries",
            "alignment_bytes":64,"global_slice_model_inputs_modified":False}
