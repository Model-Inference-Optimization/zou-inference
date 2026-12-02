"""Inert task3 prototype: async AgRs for vLLM's modular NaiveDPEP path.

Importing this module does not import torch/vLLM, create a CUDA stream, or patch
anything. A task3 worker startup hook must explicitly call install() before
constructing the model. This module must never replace shared site-packages.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Lock, get_ident
from types import SimpleNamespace
from typing import Any, Callable

EXPECTED_SOURCE_SHA256 = {
    "naive_dp_ep": "3265cd408ccb00db79933bfdc851520954a5e4aa76c2d9bae08b783cd52bc11e",
    "ubatching": "ead5b267c5e708520e2a4199b93d6790ac95863ffc24e8119b9a25f8d28ffac1",
}

_BINDINGS: Any = None
_ORIGINAL_PREPARE: Callable | None = None
_ORIGINAL_FINALIZE: Callable | None = None
_ALLOW_CUDA_GRAPH = False
_NON_DBO_STREAMS: dict[Any, Any] = {}
_STREAM_LOCK = Lock()
_INSTALLED_OPTIONS: tuple[bool] | None = None


def _record_tree(value: Any, stream: Any) -> None:
    """Make cross-stream uses visible to the CUDA caching allocator."""
    if isinstance(value, _BINDINGS.torch.Tensor):
        if value.is_cuda:
            value.record_stream(stream)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _record_tree(item, stream)
    elif isinstance(value, dict):
        for item in value.values():
            _record_tree(item, stream)


@dataclass
class _Receipt:
    result: Any
    caller_stream: Any
    producer_ready: Any
    communication_done: Any
    # Retain all explicit inputs until the receiver is called. record_stream()
    # also protects allocations if a caller drops the returned callbacks.
    keepalive: Any
    joined: bool = False

    def hook(self) -> None:
        # DBO registers this hook on the *next* microbatch. Capture the stream
        # that consumes our result instead of implicitly using the hook's
        # current stream. The current vLLM DBO has one shared compute stream.
        if not self.joined:
            self.caller_stream.wait_event(self.communication_done)
            self.joined = True

    def receive(self) -> Any:
        # Also work when invoked directly, or when DBO did not consume a hook.
        self.hook()
        _record_tree(self.result, self.caller_stream)
        return self.result


def _non_dbo_stream(device: Any) -> Any:
    with _STREAM_LOCK:
        stream = _NON_DBO_STREAMS.get(device)
        if stream is None:
            if _BINDINGS.torch.cuda.is_current_stream_capturing():
                raise RuntimeError("task3 AgRs: prewarm the communication stream before capture")
            stream = _BINDINGS.torch.cuda.Stream(device=device)
            _NON_DBO_STREAMS[device] = stream
        return stream


def _enqueue(operation: Callable[[], Any], inputs: Any, device: Any) -> _Receipt:
    b = _BINDINGS
    if getattr(device, "type", None) != "cuda":
        raise RuntimeError("task3 AgRs async prototype requires a CUDA tensor")
    if b.torch.cuda.is_current_stream_capturing() and not _ALLOW_CUDA_GRAPH:
        raise RuntimeError(
            "task3 AgRs CUDA graph path is unvalidated; use eager first, "
            "then explicitly install(allow_cuda_graph=True) for a capture canary"
        )

    caller = b.current_stream()
    ready = b.torch.cuda.Event()
    done = b.torch.cuda.Event()
    ready.record(caller)

    def submit(comm: Any) -> Any:
        comm.wait_event(ready)
        _record_tree(inputs, comm)
        result = operation()
        done.record(comm)
        return result

    if b.ubatching.dbo_enabled():
        # Do not yield here. ModularKernel._prepare/_finalize own the yield
        # points and register our completion hook on the next microbatch.
        b.ubatching.dbo_switch_to_comm()
        try:
            result = submit(b.current_stream())
        finally:
            b.ubatching.dbo_switch_to_compute()
        if b.current_stream() != caller:
            raise RuntimeError("task3 AgRs must be called from the DBO compute stream")
    else:
        with b.torch.cuda.stream(_non_dbo_stream(device)):
            result = submit(b.current_stream())

    return _Receipt(result, caller, ready, done, inputs)


def _ensure_agrs() -> None:
    communicator = _BINDINGS.get_ep_group().device_communicator
    manager = None if communicator is None else communicator.all2all_manager
    if not isinstance(manager, _BINDINGS.AgRsAll2AllManager):
        raise RuntimeError("task3 AgRs prototype was selected with a different all2all manager")


def _supports_async(self: Any) -> bool:
    return True


def _completion_callbacks(receipt: _Receipt):
    b = _BINDINGS.ubatching
    if b.dbo_enabled():
        ctx_idx = b._THREAD_ID_TO_CONTEXT[get_ident()]
        peer = b._CURRENT_CONTEXTS[(ctx_idx + 1) % b._NUM_UBATCHES]
        if peer is None:
            # The peer has left its final layer. receive() still joins our
            # communication event; there is no live peer on which to schedule it.
            return None, receipt.receive
    return receipt.hook, receipt.receive


def _prepare_async(
    self: Any,
    a1: Any,
    topk_weights: Any,
    topk_ids: Any,
    num_experts: int,
    expert_map: Any,
    apply_router_weight_on_input: bool,
    quant_config: Any,
    defer_input_quant: bool = False,
) -> tuple[Callable, Callable]:
    _ensure_agrs()
    inputs = (a1, topk_weights, topk_ids, expert_map)
    receipt = _enqueue(
        lambda: _ORIGINAL_PREPARE(
            self, a1, topk_weights, topk_ids, num_experts, expert_map,
            apply_router_weight_on_input, quant_config,
            defer_input_quant=defer_input_quant,
        ),
        inputs,
        a1.device,
    )
    return _completion_callbacks(receipt)


def _finalize_async(
    self: Any,
    output: Any,
    fused_expert_output: Any,
    topk_weights: Any,
    topk_ids: Any,
    apply_router_weight_on_input: bool,
    weight_and_reduce_impl: Any,
) -> tuple[Callable, Callable]:
    _ensure_agrs()
    inputs = (output, fused_expert_output, topk_weights, topk_ids)
    receipt = _enqueue(
        lambda: _ORIGINAL_FINALIZE(
            self, output, fused_expert_output, topk_weights, topk_ids,
            apply_router_weight_on_input, weight_and_reduce_impl,
        ),
        inputs,
        output.device,
    )
    return _completion_callbacks(receipt)


def install(*, allow_cuda_graph: bool = False) -> dict[str, str]:
    """Patch this worker process only; explicit startup call required.

    This does not bypass DBO+spec/model-runner configuration gates. The default
    refuses graph capture until the eager correctness canary has passed.
    """
    global _BINDINGS, _ORIGINAL_PREPARE, _ORIGINAL_FINALIZE
    global _ALLOW_CUDA_GRAPH, _INSTALLED_OPTIONS
    options = (allow_cuda_graph,)
    if _INSTALLED_OPTIONS is not None:
        if _INSTALLED_OPTIONS != options:
            raise RuntimeError("task3 AgRs already installed with different options")
        return dict(EXPECTED_SOURCE_SHA256)

    import torch
    from vllm.distributed import get_ep_group
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep
    from vllm.utils.torch_utils import current_stream
    from vllm.v1.worker import ubatching

    for name, module in (("naive_dp_ep", naive_dp_ep), ("ubatching", ubatching)):
        actual = sha256(Path(module.__file__).read_bytes()).hexdigest()
        if actual != EXPECTED_SOURCE_SHA256[name]:
            raise RuntimeError(f"task3 AgRs {name} source changed: {actual}")

    cls = naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular
    if cls.prepare.__module__ != naive_dp_ep.__name__:
        raise RuntimeError("task3 AgRs prepare is already patched by another overlay")
    if cls.finalize.__module__ != naive_dp_ep.__name__:
        raise RuntimeError("task3 AgRs finalize is already patched by another overlay")
    _BINDINGS = SimpleNamespace(
        torch=torch, get_ep_group=get_ep_group,
        AgRsAll2AllManager=AgRsAll2AllManager,
        current_stream=current_stream, ubatching=ubatching,
    )
    _ORIGINAL_PREPARE, _ORIGINAL_FINALIZE = cls.prepare, cls.finalize
    _ALLOW_CUDA_GRAPH = allow_cuda_graph
    cls.supports_async = _supports_async
    cls.prepare_async = _prepare_async
    cls.finalize_async = _finalize_async
    _INSTALLED_OPTIONS = options
    return dict(EXPECTED_SOURCE_SHA256)
