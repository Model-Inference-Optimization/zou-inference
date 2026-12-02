"""Humming V2 capture-only native BF16 RS fork; eager/prepare stay inherited.

This file is dependency injected for CPU protocol checks. It does not import
torch, vLLM, Triton, or install anything when imported.
"""
from collections import Counter
from dataclasses import dataclass
from threading import get_ident
import weakref

H = 4096
LOCAL_CAPACITY = 8576
GLOBAL_CAPACITY = 34304
RESOURCE_KEY = ('c64_humming_graph_rs', 'graph', 'v2-two-stream-pool')
_INSTANCES = weakref.WeakSet()
_STATE = None
_CLASS = None
_POOL_LAYOUT = None


def combine_key(D):
    return ('task3_agrs_nightly_combine', 'graph', H,
            D.torch.bfloat16, GLOBAL_CAPACITY)


@dataclass
class GraphSlot:
    comm_streams: tuple
    pending: bool = False


def stream_key(stream):
    """CUDA handle plus device, not Python identity or pool allocation count."""
    return str(stream.device), int(stream.cuda_stream)


def checked_current_stream(D, stage):
    cached = D.current_stream()
    actual = D.torch.cuda.current_stream()
    if stream_key(cached) != stream_key(actual):
        raise RuntimeError('Graph RS cached/actual stream mismatch at ' + stage +
                           ': cached=' + repr(stream_key(cached)) +
                           ' actual=' + repr(stream_key(actual)))
    return cached


def select_comm_stream(slot, caller):
    for stream in slot.comm_streams:
        if stream_key(stream) != stream_key(caller):
            return stream
    raise RuntimeError('No preinitialized communication stream distinct from compute')


def reserve_all_slots(D):
    """Single-threaded model setup, before lock; share buffers across layers."""
    global _POOL_LAYOUT
    m = D.manager()
    if D.torch.cuda.is_current_stream_capturing():
        raise RuntimeError('Graph resources must be reserved before capture')
    if len(m._persistent_resources) != m._num_ubatches * m._num_lanes:
        raise RuntimeError('Pinned WorkspaceManager slot ABI changed')
    for resources in m._persistent_resources:
        for key in (RESOURCE_KEY, combine_key(D)):
            if key in resources:
                continue
            if m.is_locked():
                raise RuntimeError('Missing graph resource before workspace lock')
            if key == RESOURCE_KEY:
                # CUDA's default pool has32 streams and wraps round-robin.
                # A fresh Stream() can alias a live compute/capture handle.
                # Reserve two different handles before capture; one caller can
                # alias at most one. Never allocate a replacement during capture.
                streams = tuple(D.torch.cuda.Stream(device=m._device) for _ in range(2))
                if len({stream_key(s) for s in streams}) != 2:
                    raise RuntimeError('Two preinitialized graph streams must differ')
                resources[key] = GraphSlot(streams)
            else:
                # Identical key/type as the parent allocator; no second buffer.
                with m._alloc_context():
                    resources[key] = D.agrs.CombineStorage(D.torch.empty(
                        (GLOBAL_CAPACITY, H), dtype=D.torch.bfloat16,
                        device=m._device))
        if resources[combine_key(D)].last_done is not None:
            raise RuntimeError('Graph combine resource contains an eager event')
        owner = resources[combine_key(D)]
        if (type(resources[RESOURCE_KEY]) is not GraphSlot or
                len(resources[RESOURCE_KEY].comm_streams) != 2 or
                len({stream_key(s) for s in resources[RESOURCE_KEY].comm_streams}) != 2 or
                type(owner) is not D.agrs.CombineStorage or
                tuple(owner.tensor.shape) != (GLOBAL_CAPACITY, H) or
                owner.tensor.dtype != D.torch.bfloat16 or
                owner.tensor.device != m._device or
                not owner.tensor.is_contiguous()):
            raise RuntimeError('Existing graph resource schema changed')
    _POOL_LAYOUT = {
        'ubatches': m._num_ubatches, 'lanes': m._num_lanes,
        'graph_slots': len(m._persistent_resources),
        'streams_reserved_before_capture': 2 * len(m._persistent_resources),
        'whole_capture_stream_policy': 'pick one of two reserved distinct handles unequal to actual compute',
        'combine_bytes_per_slot': GLOBAL_CAPACITY * H * 2,
        'combine_persistent_bytes': len(m._persistent_resources) * GLOBAL_CAPACITY * H * 2,
        'parent_combine_key_reused': True, 'per_layer_pool': False,
        'events_persistent': False,
    }


def capture_mode(D):
    """Do not use a global dbo_enabled result as a thread-context guarantee."""
    if not D.torch.cuda.is_current_stream_capturing():
        return None, None, 'eager'
    caller = checked_current_stream(D, 'capture_mode')
    b = D.agrs._B
    if not b.ub.dbo_enabled():
        return 'whole', None, None
    index = b.ub._THREAD_ID_TO_CONTEXT.get(get_ident())
    contexts = b.ub._CURRENT_CONTEXTS
    if index is None or not 0 <= index < len(contexts):
        return None, None, 'unknown_dbo_thread'
    context = contexts[index]
    if context is None or context.id != index:
        return None, None, 'unknown_dbo_context'
    if stream_key(caller) != stream_key(context.compute_stream):
        return None, None, 'not_dbo_compute_stream'
    if stream_key(context.current_stream) != stream_key(context.compute_stream):
        return None, None, 'dbo_stream_bookkeeping'
    if stream_key(context.comm_stream) == stream_key(context.compute_stream):
        return None, None, 'same_dbo_streams'
    return 'dbo', context, None


def admit(D, instance, output, partial, weights, ids, weighted, reducer):
    # No tensor values, device counters, CPU copies or extra collectives here.
    if type(reducer) is not D.agrs._B.naive.TopKWeightAndReduceNoOP:
        return False, 'non_exact_noop'
    t = D.torch
    if instance._lora_context is not None or weighted:
        return False, 'lora_or_input_weighted'
    if instance._task3_agrs_capacity_rows != GLOBAL_CAPACITY:
        return False, 'capacity'
    if any(x.ndim != 2 or not x.is_contiguous() for x in (output, partial, weights, ids)):
        return False, 'layout'
    if output.dtype != t.bfloat16 or partial.dtype != t.bfloat16:
        return False, 'not_bf16'
    rows = int(partial.shape[0])
    if (partial.shape[1] != H or output.shape[1] != H or
            not 0 <= rows <= GLOBAL_CAPACITY or
            not 0 <= int(output.shape[0]) <= LOCAL_CAPACITY or
            tuple(weights.shape) != (rows, 6) or tuple(ids.shape) != (rows, 6)):
        return False, 'shape'
    if weights.dtype != t.float32 or ids.dtype not in (t.int32, t.int64):
        return False, 'route_dtype'
    if any(x.device != output.device for x in (partial, weights, ids)):
        return False, 'mixed_device'
    return True, None


@dataclass
class GraphReceipt:
    D: object
    result: object
    caller: object
    ready: object
    done: object
    keepalive: object
    slot: GraphSlot
    comm: object
    consumed: bool = False

    def yield_hook(self):
        # The peer may compute. Only this result's own receiver joins its RS.
        return None

    def receive(self):
        if self.consumed:
            raise RuntimeError('Graph RS receipt already consumed')
        if stream_key(checked_current_stream(self.D, 'receive')) != stream_key(self.caller):
            raise RuntimeError('Graph RS receive left its compute stream')
        self.caller.wait_event(self.done)
        self.D.agrs._record_tree((self.result, self.keepalive), self.caller)
        self.slot.pending = False
        self.consumed = True
        return self.result


def enqueue(D, mode, context, slot, operation, inputs):
    if not D.torch.cuda.is_current_stream_capturing():
        raise RuntimeError('Capture-only enqueue')
    if slot.pending:
        raise RuntimeError('Graph combine slot reused before own receiver')
    caller = checked_current_stream(D, 'enqueue')
    if mode == 'whole':
        selected_comm = select_comm_stream(slot, caller)
    elif mode == 'dbo' and context is not None:
        selected_comm = context.comm_stream
    else:
        raise RuntimeError('Unknown graph capture mode')
    if stream_key(selected_comm) == stream_key(caller):
        raise RuntimeError('Graph RS needs a distinct communication stream before fork')
    # New events are recorded inside this capture; no eager event can enter.
    ready, done = D.torch.cuda.Event(), D.torch.cuda.Event()
    ready.record(caller)
    slot.pending = True

    def submit():
        comm = checked_current_stream(D, 'submit')
        if stream_key(comm) != stream_key(selected_comm):
            raise RuntimeError('Graph RS selected communication stream was not entered')
        if stream_key(comm) == stream_key(caller):
            raise RuntimeError('Graph RS needs a distinct communication stream')
        comm.wait_event(ready)
        D.agrs._record_tree(inputs, comm)
        result = operation()
        done.record(comm)
        return result

    # A failed enqueue leaves pending set: no unqualified subsequent reuse.
    if mode == 'dbo':
        if context is None or stream_key(caller) != stream_key(context.compute_stream):
            raise RuntimeError('Validated native DBO context required')
        D.agrs._B.ub.dbo_switch_to_comm()
        try:
            if stream_key(checked_current_stream(D, 'dbo_comm')) != stream_key(context.comm_stream):
                raise RuntimeError('Native DBO comm switch changed')
            result = submit()
        finally:
            D.agrs._B.ub.dbo_switch_to_compute()
            if stream_key(checked_current_stream(D, 'dbo_compute')) != stream_key(caller):
                raise RuntimeError('Native DBO compute stream not restored')
    elif mode == 'whole':
        with D.torch.cuda.stream(selected_comm):
            result = submit()
        if stream_key(checked_current_stream(D, 'whole_restore')) != stream_key(caller):
            raise RuntimeError('Whole-decode compute stream not restored')
    else:
        raise RuntimeError('Unknown graph capture mode')
    return GraphReceipt(D, result, caller, ready, done, inputs, slot, selected_comm)


def build_class(D, Parent):
    class HummingGraphRSPrepareFinalize(Parent):
        _c64_humming_graph_rs = True

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._grs_stats = Counter()
            self._grs_observed = {}
            _INSTANCES.add(self)

        def post_init_setup(self, experts):
            super().post_init_setup(experts)
            reserve_all_slots(D)

        def finalize_async(self, output, fused_expert_output, topk_weights,
                           topk_ids, apply_router_weight_on_input,
                           weight_and_reduce_impl):
            args = (output, fused_expert_output, topk_weights, topk_ids,
                    apply_router_weight_on_input, weight_and_reduce_impl)
            mode, context, reason = capture_mode(D)
            if mode is None:
                if reason != 'eager':
                    # Native workspace/callback helpers use a global nonempty
                    # thread map, so parent fallback could index an unregistered
                    # caller. No attempt to mutate DBO globals or guess a slot.
                    raise RuntimeError('Unsupported capture context: ' + reason)
                self._grs_stats['parent_' + reason] += 1
                return Parent.finalize_async(self, *args)
            allowed, reason = admit(D, self, *args)
            if not allowed:
                self._grs_stats['parent_capture_' + reason] += 1
                return Parent.finalize_async(self, *args)
            group = D.agrs._ensure_agrs(self)

            def missing():
                raise RuntimeError('Graph slot was not reserved before capture')

            slot = D.manager().get_persistent_resource(RESOURCE_KEY, missing)
            if slot.pending:
                raise RuntimeError('Graph slot reused before own receiver')
            shape = (int(topk_ids.shape[0]), H)
            storage = D.agrs._combine_storage(
                shape, fused_expert_output.dtype, fused_expert_output.device,
                self._task3_agrs_capacity_rows)
            if storage.last_done is not None:
                raise RuntimeError('Graph combine owner contains an eager event')
            if (fused_expert_output.untyped_storage().data_ptr() !=
                    storage.tensor.untyped_storage().data_ptr() or
                    fused_expert_output.stride() != (H, 1) or
                    fused_expert_output.storage_offset() != 0):
                raise RuntimeError('NoOP partial must alias the parent graph combine owner')
            # Exact original NoOP reducer; native Humming already produced its
            # BF16 result. Do not re-quantize, change reduction law or counts.
            out = weight_and_reduce_impl.apply(
                # Native NoOP skips its copy only on object identity. The
                # owner was validated above, so preserve native sync semantics.
                output=fused_expert_output,
                fused_expert_output=fused_expert_output,
                topk_weights=topk_weights, topk_ids=topk_ids,
                apply_router_weight_on_input=apply_router_weight_on_input)
            receipt = enqueue(
                D, mode, context, slot,
                lambda: group.combine_into_output(
                    out, output,
                    is_sequence_parallel=self.is_sequence_parallel),
                (out, output, fused_expert_output, topk_ids, topk_weights,
                 storage.tensor))
            # Never store receipt.done into the graph combine owner.
            self._grs_stats['capture_' + mode] += 1
            self._grs_observed = {
                'mode': mode, 'partial_rows': shape[0],
                'output_rows': int(output.shape[0]),
                'partial_dtype': str(fused_expert_output.dtype),
                'capture_local_events': True,
                'native_BF16_combine': True,
                'prepare_unchanged': True,
                'graph_owner_has_eager_event': False,
                'caller_stream_key': list(stream_key(receipt.caller)),
                'comm_stream_key': list(stream_key(receipt.comm)),
                'actual_cached_streams_checked': True,
            }
            def receive():
                receipt.receive()
                return None
            return D.agrs._callbacks(receipt, receive)

    HummingGraphRSPrepareFinalize.__module__ = __name__
    return HummingGraphRSPrepareFinalize


def status():
    return {
        'installation': _STATE, 'pool_layout': _POOL_LAYOUT,
        'instances': [{
            'class': type(o).__name__, 'observed': o._grs_observed,
            'python_calls_not_graph_replays': dict(o._grs_stats),
        } for o in list(_INSTANCES)],
        'gpu_qualified': False, 'full_model_qualified': False,
        'formal_score': None,
    }


def install(worker):
    global _CLASS, _STATE
    import os
    if _STATE is not None:
        raise RuntimeError('Fresh process only')
    if os.environ.get('SYN_HUMMING_GRAPH_RS') != '1':
        raise RuntimeError('Explicit SYN_HUMMING_GRAPH_RS=1 required')
    if getattr(worker.model_runner, 'model', None) is not None:
        raise RuntimeError('Install before model construction')
    from .integrity import verify
    pins = verify()
    from c64_humming_singlepacket import pf as parent
    from c64_humming_prequant import pf as quant_parent
    from c64_humming import agrs
    Parent = parent._CLASS
    if (Parent is None or Parent.__module__ != parent.__name__ or
            Parent.__name__ != 'HummingSinglePacketPrepareFinalize' or
            not Parent._c64_humming_singlepacket or parent._STATE is None or
            not parent._STATE.get('single_factory') or
            not parent._STATE.get('native_finalize_unchanged') or
            parent._INSTANCES or quant_parent._INSTANCES):
        raise RuntimeError('Exact fresh V2 factory required, no existing PFs')
    if Parent.finalize_async is not agrs._finalize_async:
        raise RuntimeError('Unexpected parent finalizer')
    from types import SimpleNamespace
    D = SimpleNamespace(torch=agrs._B.torch, agrs=agrs,
                        manager=agrs._B.current_workspace_manager,
                        current_stream=agrs._B.current_stream)
    _CLASS = build_class(D, Parent)
    # V2's only native factory wrapper reads its module _CLASS at call time.
    # Replace this scoped factory target, never wrap native factories again.
    parent._CLASS = _CLASS
    parent._STATE['native_finalize_unchanged'] = False
    parent._STATE['graph_finalize_adapter'] = 'c64_humming_graph_rs'
    _STATE = {
        'pins': pins, 'parent_class': Parent.__module__ + '.' + Parent.__name__,
        'factory': 'V2 module _CLASS target replaced before model construction',
        'native_factory_wrappers_added': 0, 'prepare_unchanged': True,
        'eager_finalize': 'inherited V2 parent',
        'capture_finalize': 'exact BF16/H4096/NoOP native RS fork/own join',
        'parent_status_scope': 'V2 native_finalize_unchanged describes its base only',
        'gpu_qualified': False, 'full_model_qualified': False,
    }
    return status()
