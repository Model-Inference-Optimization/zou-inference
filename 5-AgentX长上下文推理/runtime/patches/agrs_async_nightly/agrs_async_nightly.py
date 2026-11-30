"""Opt-in CUDA AgRs overlap for pinned vLLM be47189f3.

Collectives alone move to the comm stream. Quantization, route weighting and
scale postprocessing stay on compute. Graph capture uses a single-stream
fallback; eager DBO yields are owned by ModularKernel, not this adapter.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Lock, get_ident
from types import SimpleNamespace
from typing import Any

EXPECTED_SOURCES = {
    "model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py": "7c1b41fbfe1a78cab47be466cb152a450fec5e9557d47ad8172e2df8c3d81f8a",
    "model_executor/layers/fused_moe/modular_kernel.py": "0692f353e2ba6596c1d4abbad549b533e6838d0f8153b186686a9514c98b9b0a",
    "v1/worker/ubatching.py": "a5cecb63e1d5ea0f284f5f4e7023ce4ef8df4084b09c03ee7c3259878c464974",
    "v1/worker/workspace.py": "94f300f4999e7f1872f33cabeb22ccc1276323273d34b6771f0aa284c65c5233",
    "distributed/device_communicators/all2all.py": "6742f0a423c98cdef2e73b808d84c6773271f4738a6ebab356dd21b2f241b5dc",
}
_B = None
_ORIGINAL_PREPARE = _ORIGINAL_FINALIZE = _ORIGINAL_INIT = None
_STREAMS = {}
_LOCK = Lock()
_INSTALLED = False


def _record_tree(value, stream):
    if isinstance(value, _B.torch.Tensor):
        if value.is_cuda:
            value.record_stream(stream)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _record_tree(item, stream)
    elif isinstance(value, dict):
        for item in value.values():
            _record_tree(item, stream)


@dataclass
class Receipt:
    result: Any
    caller: Any
    ready: Any
    done: Any
    keepalive: Any
    joined: bool = False

    def hook(self):
        if not self.joined:
            self.caller.wait_event(self.done)
            self.joined = True

    def yield_hook(self):
        # ModularKernel installs this on the peer to request a CPU handoff.
        # Waiting here would serialize the peer's compute behind our collective
        # and destroy overlap. Only our own receiver joins the event.
        return None

    def receive(self):
        self.hook()
        _record_tree(self.result, self.caller)
        return self.result


def _comm_stream(device):
    with _LOCK:
        if device not in _STREAMS:
            _STREAMS[device] = _B.torch.cuda.Stream(device=device)
        return _STREAMS[device]


def _enqueue(operation, inputs, device):
    if _B.torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Capture must take the same-stream fallback")
    caller = _B.current_stream()
    ready, done = _B.torch.cuda.Event(), _B.torch.cuda.Event()
    ready.record(caller)

    def submit():
        comm = _B.current_stream()
        comm.wait_event(ready)
        _record_tree(inputs, comm)
        result = operation()
        done.record(comm)
        return result

    if _B.ub.dbo_enabled():
        idx = _B.ub._THREAD_ID_TO_CONTEXT[get_ident()]
        ctx = _B.ub._CURRENT_CONTEXTS[idx]
        if caller != ctx.compute_stream:
            raise RuntimeError("AgRs must enter from the DBO compute stream")
        # No CPU yield here: ModularKernel registers completion and yields.
        _B.ub.dbo_switch_to_comm()
        try:
            result = submit()
        finally:
            _B.ub.dbo_switch_to_compute()
    else:
        with _B.torch.cuda.stream(_comm_stream(device)):
            result = submit()
    return Receipt(result, caller, ready, done, inputs)


def _callbacks(receipt, receiver=None):
    receive = receipt.receive if receiver is None else receiver
    if _B.ub.dbo_enabled():
        idx = _B.ub._THREAD_ID_TO_CONTEXT[get_ident()]
        if _B.ub._CURRENT_CONTEXTS[(idx + 1) % _B.ub._NUM_UBATCHES] is None:
            return None, receive
    return receipt.yield_hook, receive


def _ensure_agrs(self):
    group = _B.get_ep_group()
    comm = group.device_communicator
    if comm is None or not isinstance(comm.all2all_manager, _B.AgRsAll2AllManager):
        raise RuntimeError("Task3 nightly overlay requires the AgRs manager")
    if self._lora_context is not None:
        raise RuntimeError("LoRA mapping mutation is outside this EP overlap contract")
    return group


@dataclass
class CombineStorage:
    tensor: Any
    last_done: Any = None


def _combine_storage(shape, dtype, device, capacity=None):
    if len(shape) != 2:
        raise ValueError("AgRs expects a two-dimensional combine tensor")
    manager = _B.current_workspace_manager()
    if capacity is None:
        config = _B.get_current_vllm_config()
        capacity = max(int(config.scheduler_config.max_num_batched_tokens), int(getattr(config.scheduler_config, "max_num_scheduled_tokens", 0) or 0)) * int(config.parallel_config.data_parallel_size)
    if shape[0] > capacity:
        raise ValueError("Combine rows exceed configured full DP capacity")
    capturing = _B.torch.cuda.is_current_stream_capturing()
    # Eager collectives own an external completion event. CUDA forbids both
    # querying it and adding its wait inside a capture, even after a device
    # join. Separate storage domains give the graph no dependency on eager
    # communication, while leaving eager reuse fully event-ordered.
    domain = "graph" if capturing else "eager"
    key = ("task3_agrs_nightly_combine", domain, shape[1], dtype, capacity)
    # WorkspaceManager also partitions by ubatch and execution lane. Each
    # domain is shared across sequential layers, not allocated per MoE layer.
    storage = manager.get_persistent_resource(
        key, lambda: CombineStorage(_B.torch.empty((capacity, shape[1]), dtype=dtype, device=device))
    )
    if storage.last_done is not None:
        if capturing:
            raise RuntimeError("A graph combine buffer cannot own an eager event")
        _B.current_stream().wait_event(storage.last_done)
    return storage


def _allocate_combine_input(self, shape, dtype, device):
    return _combine_storage(shape, dtype, device, self._task3_agrs_capacity_rows).tensor[:shape[0]]


def _prepare_async(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                   apply_router_weight_on_input, quant_config, defer_input_quant=False):
    group = _ensure_agrs(self)
    if _B.torch.cuda.is_current_stream_capturing():
        result = _ORIGINAL_PREPARE(
            self, a1, topk_weights, topk_ids, num_experts, expert_map,
            apply_router_weight_on_input, quant_config, defer_input_quant)
        return None, lambda: result
    if apply_router_weight_on_input:
        if topk_ids.shape[1] != 1:
            raise ValueError("Input router weighting requires topk=1")
        a1 = a1 * topk_weights.to(a1.dtype)
    a1q, scales, original_scale = _B.naive._quantize_and_setup_dispatch(
        a1, quant_config, defer_input_quant)
    # No native prepare call on the comm stream: it would hand off twice.
    receipt = _enqueue(
        lambda: group.dispatch(a1q, topk_weights, topk_ids,
                               is_sequence_parallel=self.is_sequence_parallel,
                               extra_tensors=scales),
        (a1, a1q, topk_weights, topk_ids, scales, original_scale), a1.device)

    def receive():
        res = receipt.receive()
        if scales is None:
            gathered, weights, ids = res
            scale = original_scale
        else:
            gathered, weights, ids, gathered_scales = res
            scale = _B.naive._unwrap_scale_and_prepare_for_moe(gathered_scales, quant_config)
        return gathered, scale, None, ids, weights
    return _callbacks(receipt, receive)


def _finalize_async(self, output, fused_expert_output, topk_weights, topk_ids,
                    apply_router_weight_on_input, weight_and_reduce_impl):
    group = _ensure_agrs(self)
    if _B.torch.cuda.is_current_stream_capturing():
        _ORIGINAL_FINALIZE(self, output, fused_expert_output, topk_weights,
                           topk_ids, apply_router_weight_on_input, weight_and_reduce_impl)
        return None, lambda: None
    naive = _B.naive
    if isinstance(weight_and_reduce_impl, naive.TopKWeightAndReduceDelegate):
        weight_and_reduce_impl = naive.TopKWeightAndReduceContiguous()
    shape = (topk_ids.shape[0], fused_expert_output.shape[-1])
    storage = _combine_storage(shape, fused_expert_output.dtype, fused_expert_output.device, self._task3_agrs_capacity_rows)
    combine_input = storage.tensor[:shape[0]]
    # B12X NoOP generally aliases this buffer through allocate_fused_expert_output;
    # other callers/reducers copy or reduce into the same isolated staging area.
    out = weight_and_reduce_impl.apply(
        output=combine_input, fused_expert_output=fused_expert_output,
        topk_weights=topk_weights, topk_ids=topk_ids,
        apply_router_weight_on_input=apply_router_weight_on_input)
    receipt = _enqueue(
        lambda: group.combine_into_output(out, output, is_sequence_parallel=self.is_sequence_parallel),
        (out, output, fused_expert_output, topk_ids, topk_weights, storage.tensor), output.device)
    storage.last_done = receipt.done

    def receive():
        receipt.receive()
        return None
    return _callbacks(receipt, receive)


def _init(self, *args, **kwargs):
    _ORIGINAL_INIT(self, *args, **kwargs)
    config = _B.get_current_vllm_config()
    self._task3_agrs_capacity_rows = max(int(config.scheduler_config.max_num_batched_tokens), int(getattr(config.scheduler_config, "max_num_scheduled_tokens", 0) or 0)) * int(config.parallel_config.data_parallel_size)


def install():
    global _B, _ORIGINAL_PREPARE, _ORIGINAL_FINALIZE, _ORIGINAL_INIT, _INSTALLED
    if _INSTALLED:
        return dict(EXPECTED_SOURCES)
    import torch
    import vllm
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_ep_group
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep
    from vllm.utils.torch_utils import current_stream
    from vllm.v1.worker import ubatching
    from vllm.v1.worker.workspace import current_workspace_manager
    root = Path(vllm.__file__).resolve().parent
    for relative, expected in EXPECTED_SOURCES.items():
        observed = sha256((root / relative).read_bytes()).hexdigest()
        if observed != expected:
            raise RuntimeError(f"Nightly source drift: {relative}: {observed}")
    cls = naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular
    if cls.prepare.__module__ != naive_dp_ep.__name__ or cls.finalize.__module__ != naive_dp_ep.__name__:
        raise RuntimeError("Do not stack the old AgRs overlay")
    _B = SimpleNamespace(torch=torch, ub=ubatching, naive=naive_dp_ep,
        current_stream=current_stream, get_ep_group=get_ep_group,
        current_workspace_manager=current_workspace_manager,
        get_current_vllm_config=get_current_vllm_config,
        AgRsAll2AllManager=AgRsAll2AllManager)
    _ORIGINAL_PREPARE, _ORIGINAL_FINALIZE = cls.prepare, cls.finalize
    _ORIGINAL_INIT, cls.__init__ = cls.__init__, _init
    cls.supports_async = lambda self: True
    cls.supports_dbo = lambda self: True
    cls.prepare_async, cls.finalize_async = _prepare_async, _finalize_async
    cls._allocate_combine_input = _allocate_combine_input
    _INSTALLED = True
    return dict(EXPECTED_SOURCES)
