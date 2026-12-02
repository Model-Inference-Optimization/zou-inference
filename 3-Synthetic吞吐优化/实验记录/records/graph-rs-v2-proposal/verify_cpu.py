"""Protocol fixtures only: no torch/vLLM/Triton imports or GPU work."""
import ast
from dataclasses import dataclass
from contextlib import contextmanager, nullcontext
import importlib.util
import json
import os
from pathlib import Path
import sys
from threading import get_ident
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('graph_rs_cpu', ROOT / 'c64_humming_graph_rs' / 'graph_rs.py')
g = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = g
spec.loader.exec_module(g)
passed = []


def check(name, fn):
    fn()
    passed.append(name)


def raises(fn, text):
    try:
        fn()
    except RuntimeError as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError('Expected RuntimeError: ' + text)


class Tensor:
    next_pointer = 1000
    def __init__(self, shape, dtype='bf16', device='cuda:fixture', contiguous=True):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.ndim, self.contiguous = len(self.shape), contiguous
        Tensor.next_pointer += 1
        self.pointer = Tensor.next_pointer

    def is_contiguous(self):
        return self.contiguous

    def data_ptr(self):
        return self.pointer

    def untyped_storage(self):
        return self

    def stride(self):
        return (self.shape[1], 1)

    def storage_offset(self):
        return 0

    def __getitem__(self, value):
        assert isinstance(value, slice)
        result = Tensor((min(self.shape[0], value.stop), *self.shape[1:]), self.dtype, self.device)
        result.pointer = self.pointer
        return result


class Stream:
    next_handle = 0
    def __init__(self, name, log):
        self.name, self.log = name, log
        Stream.next_handle += 1
        self.cuda_stream, self.device = Stream.next_handle, 'cuda:fixture'

    def wait_event(self, event):
        self.log.append(('wait', self.name, event.id))


class Event:
    def __init__(self, state):
        state.event_count += 1
        self.id, self.state = state.event_count, state
        state.log.append(('event-created', self.id, state.capture))

    def record(self, stream):
        self.state.log.append(('record', stream.name, self.id))


class Manager:
    def __init__(self):
        self._num_ubatches, self._num_lanes = 2, 2
        self._persistent_resources = [{} for _ in range(4)]
        self._device, self._locked, self.slot = 'cuda:fixture', False, 0
        self._alloc_context = nullcontext

    def is_locked(self):
        return self._locked

    def get_persistent_resource(self, key, factory):
        resources = self._persistent_resources[self.slot]
        if key not in resources:
            if self._locked:
                raise RuntimeError('locked')
            resources[key] = factory()
        return resources[key]


class NoOP:
    def __init__(self, state):
        self.state = state

    def apply(self, **kwargs):
        self.state.log.append(('reduce-apply', kwargs))
        assert kwargs['output'] is kwargs['fused_expert_output']
        return kwargs['fused_expert_output']


@dataclass
class CombineStorage:
    tensor: object
    last_done: object = None


class Parent:
    def __init__(self):
        self._lora_context = None
        self._task3_agrs_capacity_rows = g.GLOBAL_CAPACITY
        self.is_sequence_parallel = False

    def post_init_setup(self, experts):
        self.parent_post = experts

    def prepare(self, *args):
        return ('inherited-prepare', args)

    def prepare_async(self, *args):
        return ('inherited-prepare-async', args)

    def finalize_async(self, *args):
        self.parent_args = args
        return 'parent-hook', lambda: 'parent-result'


def fixture():
    s = NS(log=[], capture=False, event_count=0, stream_count=0, tensor_count=0)
    s.compute = Stream('compute', s.log)
    s.current = s.compute
    manager = Manager()

    def new_stream(device):
        assert not s.capture
        s.stream_count += 1
        return Stream('reserved' + str(s.stream_count), s.log)

    @contextmanager
    def switch(stream):
        previous, s.current = s.current, stream
        try:
            yield
        finally:
            s.current = previous

    def empty(shape, dtype, device):
        assert not s.capture
        s.tensor_count += 1
        return Tensor(shape, dtype, device)

    cuda = NS(is_current_stream_capturing=lambda: s.capture,
              Stream=new_stream, Event=lambda: Event(s), stream=switch,
              current_stream=lambda: s.current)
    torch = NS(cuda=cuda, empty=empty, bfloat16='bf16',
               float32='fp32', int32='i32', int64='i64')
    ub = NS(_THREAD_ID_TO_CONTEXT={}, _CURRENT_CONTEXTS=[], _NUM_UBATCHES=2)
    ub.dbo_enabled = lambda: bool(ub._THREAD_ID_TO_CONTEXT)
    def dbo_switch(name):
        ctx = ub._CURRENT_CONTEXTS[ub._THREAD_ID_TO_CONTEXT[get_ident()]]
        s.current = getattr(ctx, name)
        ctx.current_stream = s.current
    ub.dbo_switch_to_comm = lambda: dbo_switch('comm_stream')
    ub.dbo_switch_to_compute = lambda: dbo_switch('compute_stream')

    def combine(value, output, **kw):
        s.log.append(('RS', s.current.name, value, output, kw))
        return 'not-a-finalizer-result'

    group = NS(combine_into_output=combine)

    def storage(shape, dtype, device, capacity):
        assert s.capture
        key = ('task3_agrs_nightly_combine', 'graph', shape[1], dtype, capacity)
        result = manager.get_persistent_resource(key, lambda: (_ for _ in ()).throw(RuntimeError('missing graph storage')))
        if result.last_done is not None:
            raise RuntimeError('Graph owner contains eager event')
        return result

    agrs = NS(CombineStorage=CombineStorage,
              _ensure_agrs=lambda instance: group,
              _combine_storage=storage,
              _record_tree=lambda value, stream: s.log.append(('record-tree', stream.name, value)))
    agrs._B = NS(torch=torch, ub=ub, current_stream=lambda: s.current,
                 naive=NS(TopKWeightAndReduceNoOP=NoOP))

    def callbacks(receipt, receiver):
        s.receipt = receipt
        if ub.dbo_enabled():
            index = ub._THREAD_ID_TO_CONTEXT[get_ident()]
            if ub._CURRENT_CONTEXTS[(index + 1) % ub._NUM_UBATCHES] is None:
                return None, receiver
        return receipt.yield_hook, receiver

    agrs._callbacks = callbacks
    D = NS(torch=torch, agrs=agrs, manager=lambda: manager,
           current_stream=lambda: s.current)
    C = g.build_class(D, Parent)
    obj = C()
    obj.post_init_setup('real-experts-fixture')
    args = (Tensor((80, 4096)), Tensor((320, 4096)),
            Tensor((320, 6), 'fp32'), Tensor((320, 6), 'i64'), False, NoOP(s))
    args[1].pointer = manager._persistent_resources[0][g.combine_key(D)].tensor.pointer
    return s, manager, D, obj, args


def test_inert_and_inherited():
    s, m, D, obj, args = fixture()
    assert type(obj).prepare is Parent.prepare
    assert type(obj).prepare_async is Parent.prepare_async
    hook, receive = obj.finalize_async(*args)
    assert hook == 'parent-hook' and receive() == 'parent-result'
    assert obj.parent_args == args and s.event_count == 0
    assert not {'torch', 'vllm', 'triton'} & sys.modules.keys()


def test_pools():
    s, m, D, obj, args = fixture()
    assert s.stream_count == 8 and s.tensor_count == 4
    for _ in range(43):
        obj.post_init_setup('same-real-experts')
    assert s.stream_count == 8 and s.tensor_count == 4
    assert len({id(r[g.RESOURCE_KEY]) for r in m._persistent_resources}) == 4
    assert len({id(r[g.combine_key(D)].tensor) for r in m._persistent_resources}) == 4
    m._locked = True
    obj.post_init_setup('same-real-experts')
    del m._persistent_resources[3][g.RESOURCE_KEY]
    raises(lambda: g.reserve_all_slots(D), 'before workspace lock')


def test_capture_creation_forbidden():
    s, m, D, obj, args = fixture()
    s.capture = True
    raises(lambda: g.reserve_all_slots(D), 'before capture')


def test_whole_fork_join():
    s, m, D, obj, args = fixture()
    s.capture = True
    before = (s.stream_count, s.tensor_count)
    hook, receive = obj.finalize_async(*args)
    receipt = s.receipt
    assert m._persistent_resources[0][g.RESOURCE_KEY].pending
    assert before == (s.stream_count, s.tensor_count)
    assert s.current is s.compute and receipt.caller is s.compute
    assert s.log[-2][0] == 'RS' and s.log[-2][1] == 'reserved1'
    assert not any(x[0] == 'wait' and x[1] == 'compute' for x in s.log)
    s.log.append(('shared-MLP', s.current.name))
    hook()
    assert s.log[-1] == ('shared-MLP', 'compute')
    assert receive() is None
    join = next(i for i, x in enumerate(s.log) if x[:2] == ('wait', 'compute'))
    shared = s.log.index(('shared-MLP', 'compute'))
    assert join > shared
    assert not receipt.slot.pending
    assert m._persistent_resources[0][g.combine_key(D)].last_done is None
    assert all(x[2] is True for x in s.log if x[0] == 'event-created')
    assert raises(lambda: receive(), 'already consumed') is None


def test_pending_and_current_stream():
    s, m, D, obj, args = fixture()
    s.capture = True
    _, receive = obj.finalize_async(*args)
    raises(lambda: obj.finalize_async(*args), 'before own receiver')
    s.current = Stream('wrong', s.log)
    raises(receive, 'left its compute stream')
    s.current = s.compute
    receive()


def test_new_events_and_slot_isolation():
    s, m, D, obj, args = fixture()
    s.capture = True
    _, first = obj.finalize_async(*args)
    receipt1 = s.receipt
    m.slot = 1
    args[1].pointer = m._persistent_resources[1][g.combine_key(D)].tensor.pointer
    _, second = obj.finalize_async(*args)
    receipt2 = s.receipt
    assert receipt1.slot is not receipt2.slot
    assert (receipt1.ready.id, receipt1.done.id) != (receipt2.ready.id, receipt2.done.id)
    second()
    m.slot = 0
    first()
    args[1].pointer = m._persistent_resources[0][g.combine_key(D)].tensor.pointer
    _, third = obj.finalize_async(*args)
    assert s.receipt.ready.id > receipt2.done.id
    third()


def enable_dbo(s, D, peer=True):
    ub = D.agrs._B.ub
    ctx = NS(id=0, compute_stream=s.compute, current_stream=s.compute,
             comm_stream=Stream('native-comm', s.log))
    ub._CURRENT_CONTEXTS = [ctx, NS(id=1) if peer else None]
    ub._THREAD_ID_TO_CONTEXT[get_ident()] = 0
    return ctx


def test_native_dbo():
    s, m, D, obj, args = fixture()
    ctx = enable_dbo(s, D)
    s.capture = True
    hook, receive = obj.finalize_async(*args)
    assert callable(hook) and s.current is ctx.compute_stream
    assert ctx.current_stream is ctx.compute_stream
    assert any(x[:2] == ('RS', 'native-comm') for x in s.log)
    assert not any(x[:2] == ('wait', 'compute') for x in s.log)
    hook()
    assert receive() is None
    assert obj._grs_observed['mode'] == 'dbo'


def test_native_tail():
    s, m, D, obj, args = fixture()
    enable_dbo(s, D, peer=False)
    s.capture = True
    hook, receive = obj.finalize_async(*args)
    assert hook is None
    receive()


def test_unknown_dbo():
    s, m, D, obj, args = fixture()
    s.capture = True
    D.agrs._B.ub._THREAD_ID_TO_CONTEXT[-1] = 0
    raises(lambda: obj.finalize_async(*args), 'unknown_dbo_thread')
    assert s.event_count == 0
    D.agrs._B.ub._THREAD_ID_TO_CONTEXT.clear()
    ctx = enable_dbo(s, D)
    s.current = ctx.comm_stream
    raises(lambda: obj.finalize_async(*args), 'not_dbo_compute_stream')
    assert s.event_count == 0
    s.current = s.compute
    ctx.current_stream = ctx.comm_stream
    raises(lambda: obj.finalize_async(*args), 'dbo_stream_bookkeeping')


def test_unknown_layout_and_reducer():
    class SubNoOP(NoOP):
        pass
    s, m, D, obj, args = fixture()
    s.capture = True
    for index, value in [(0, Tensor((80, 4096), 'fp16')),
                         (1, Tensor((320, 4096), contiguous=False)),
                         (2, Tensor((319, 6), 'fp32')),
                         (3, Tensor((320, 6), 'i16')),
                         (4, True), (5, SubNoOP(s))]:
        changed = list(args)
        changed[index] = value
        hook, receive = obj.finalize_async(*changed)
        assert hook == 'parent-hook'
    assert s.event_count == 0


def test_external_event_rejected():
    s, m, D, obj, args = fixture()
    m._persistent_resources[0][g.combine_key(D)].last_done = object()
    s.capture = True
    raises(lambda: obj.finalize_async(*args), 'eager event')
    assert s.event_count == 0


def test_exception_restores_dbo():
    s, m, D, obj, args = fixture()
    ctx = enable_dbo(s, D)
    s.capture = True
    def failed(*a, **kw):
        raise RuntimeError('RS failure fixture')
    D.agrs._ensure_agrs = lambda instance: NS(combine_into_output=failed)
    raises(lambda: obj.finalize_async(*args), 'RS failure fixture')
    assert s.current is ctx.compute_stream
    assert ctx.current_stream is ctx.compute_stream
    assert m._persistent_resources[0][g.RESOURCE_KEY].pending


def test_all_slots_multilayer_and_transitions():
    s, m, D, obj, args = fixture()
    for m.slot in range(4):
        args[1].pointer = m._persistent_resources[m.slot][g.combine_key(D)].tensor.pointer
        s.capture = True
        for _ in range(43):
            _, receive = obj.finalize_async(*args)
            receive()
        s.capture = False
        hook, _ = obj.finalize_async(*args)
        assert hook == 'parent-hook'
        s.current = Stream('new-capture-compute-' + str(m.slot), s.log)
        s.capture = True
        _, receive = obj.finalize_async(*args)
        receive()
    assert s.stream_count == 8 and s.tensor_count == 4
    assert all(r[g.combine_key(D)].last_done is None for r in m._persistent_resources)


def test_zero_uneven_and_id32_controlflow():
    s, m, D, obj, args = fixture()
    s.capture = True
    for local, global_rows in [(0, 240), (80, 4415), (4175, 4415), (1, 1)]:
        changed = (Tensor((local, 4096)), Tensor((global_rows, 4096)),
                   Tensor((global_rows, 6), 'fp32'), Tensor((global_rows, 6), 'i32'), False, NoOP(s))
        changed[1].pointer = m._persistent_resources[0][g.combine_key(D)].tensor.pointer
        _, receive = obj.finalize_async(*changed)
        receive()
        rs = [x for x in s.log if x[0] == 'RS'][-1]
        assert rs[2] is changed[1] and rs[3] is changed[0]


def test_install_static_scope():
    tree = ast.parse((ROOT / 'c64_humming_graph_rs' / 'graph_rs.py').read_text())
    install = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'install')
    code = ast.unparse(install)
    assert 'parent._CLASS = _CLASS' in code
    assert 'Parent.finalize_async is not agrs._finalize_async' in code
    assert 'parent._INSTANCES' in code and 'quant_parent._INSTANCES' in code
    assert 'maybe_make_prepare_finalize' not in code
    assert 'setattr' not in code
    build = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'build_class')
    cls = next(x for x in build.body if isinstance(x, ast.ClassDef))
    assert not {'prepare', 'prepare_async', 'finalize'} & {x.name for x in cls.body if isinstance(x, ast.FunctionDef)}


def test_noop_alias_required():
    s, m, D, obj, args = fixture()
    s.capture = True
    args[1].pointer += 1
    raises(lambda: obj.finalize_async(*args), 'must alias')
    assert s.event_count == 0


def test_existing_parent_storage_reused():
    s, m, D, obj, args = fixture()
    old = [r[g.combine_key(D)] for r in m._persistent_resources]
    g.reserve_all_slots(D)
    assert old == [r[g.combine_key(D)] for r in m._persistent_resources]
    old[3].tensor.dtype = 'fp16'
    raises(lambda: g.reserve_all_slots(D), 'schema changed')


def test_real_install_class_swap():
    s, m, D, obj, args = fixture()
    namespace = 'c64_humming_graph_rs'
    class NativeParent:
        _c64_humming_singlepacket = True
        prepare = Parent.prepare
        prepare_async = Parent.prepare_async
        def __init__(self):
            pass
    NativeParent.__name__ = 'HummingSinglePacketPrepareFinalize'
    NativeParent.__module__ = 'c64_humming_singlepacket.pf'
    agrs = D.agrs
    agrs._B.current_workspace_manager = lambda: m
    agrs._finalize_async = Parent.finalize_async
    NativeParent.finalize_async = agrs._finalize_async
    parent = NS(__name__=NativeParent.__module__, _CLASS=NativeParent,
                _STATE={'single_factory': True, 'native_finalize_unchanged': True},
                _INSTANCES=[])
    def factory():
        return parent._CLASS()
    assert type(factory()) is NativeParent
    quant_parent = NS(_INSTANCES=[])
    fake = {
        namespace + '.integrity': NS(verify=lambda: {'cpu_fake_pins': True}),
        'c64_humming_singlepacket': NS(pf=parent),
        'c64_humming_prequant': NS(pf=quant_parent),
        'c64_humming': NS(agrs=agrs),
    }
    old = {key: sys.modules.get(key) for key in fake}
    old_package, old_state, old_class = g.__package__, g._STATE, g._CLASS
    old_optin = os.environ.get('SYN_HUMMING_GRAPH_RS')
    try:
        sys.modules.update(fake)
        g.__package__ = namespace
        g._STATE = None
        os.environ['SYN_HUMMING_GRAPH_RS'] = '1'
        worker = NS(model_runner=NS(model=None))
        # Existing instances are rejected before target replacement.
        parent._INSTANCES = [object()]
        raises(lambda: g.install(worker), 'Exact fresh V2')
        parent._INSTANCES = []
        worker.model_runner.model = object()
        raises(lambda: g.install(worker), 'before model construction')
        worker.model_runner.model = None
        old_finalizer = NativeParent.finalize_async
        NativeParent.finalize_async = lambda *a: None
        raises(lambda: g.install(worker), 'Unexpected parent finalizer')
        NativeParent.finalize_async = old_finalizer
        parent._STATE['single_factory'] = False
        raises(lambda: g.install(worker), 'Exact fresh V2')
        parent._STATE['single_factory'] = True
        g.install(worker)
        assert parent._CLASS is g._CLASS
        assert issubclass(parent._CLASS, NativeParent)
        assert type(factory()) is parent._CLASS
        assert parent._CLASS.prepare is NativeParent.prepare
        assert parent._CLASS.prepare_async is NativeParent.prepare_async
        assert parent._STATE['native_finalize_unchanged'] is False
        assert parent._STATE['graph_finalize_adapter'] == namespace
        raises(lambda: g.install(worker), 'Fresh process')
    finally:
        g.__package__, g._STATE, g._CLASS = old_package, old_state, old_class
        for key, previous in old.items():
            if previous is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = previous
        if old_optin is None:
            os.environ.pop('SYN_HUMMING_GRAPH_RS', None)
        else:
            os.environ['SYN_HUMMING_GRAPH_RS'] = old_optin


def test_pooled_stream_alias_is_selected_around():
    s,m,D,obj,args=fixture()
    slot=m._persistent_resources[0][g.RESOURCE_KEY]
    # Separate Python stream object, identical underlying handle/device.
    old_compute=s.compute
    s.compute=Stream('changed-capture-alias',s.log)
    s.compute.cuda_stream=slot.comm_streams[0].cuda_stream
    s.current=s.compute;s.capture=True
    _,receive=obj.finalize_async(*args)
    assert g.stream_key(s.receipt.comm)==g.stream_key(slot.comm_streams[1])
    assert g.stream_key(s.receipt.comm)!=g.stream_key(s.compute)
    receive()
    # Opposite reserved handle can be the compute stream on next capture.
    s.compute=Stream('changed-capture-alias-other',s.log)
    s.compute.cuda_stream=slot.comm_streams[1].cuda_stream;s.current=s.compute
    _,receive=obj.finalize_async(*args)
    assert g.stream_key(s.receipt.comm)==g.stream_key(slot.comm_streams[0])
    receive()
    assert s.stream_count==8  # No streams created inside either capture.


def test_real_32_pool_wrap_reproduced_cpu():
    log=[];pool=[Stream('pool'+str(i),log) for i in range(32)]
    counter=0
    def next_stream():
        nonlocal counter
        value=pool[counter%32];counter+=1;return value
    comm0,comm1=next_stream(),next_stream()
    for _ in range(30):next_stream()
    caller=next_stream()
    assert caller is comm0  # Exact old one-stream failure after pool wraps.
    slot=g.GraphSlot((comm0,comm1))
    assert g.select_comm_stream(slot,caller) is comm1
    mustbad=g.GraphSlot((comm0,comm0))
    raises(lambda:g.select_comm_stream(mustbad,caller),'No preinitialized')


def test_actual_cached_mismatch_rejected():
    s,m,D,obj,args=fixture();s.capture=True
    stale=Stream('stale-cached',s.log)
    D.current_stream=lambda:stale
    raises(lambda:obj.finalize_async(*args),'cached/actual stream mismatch')
    assert s.event_count==0
    assert not m._persistent_resources[0][g.RESOURCE_KEY].pending


def test_same_native_dbo_handle_rejected():
    s,m,D,obj,args=fixture();ctx=enable_dbo(s,D);s.capture=True
    ctx.comm_stream.cuda_stream=ctx.compute_stream.cuda_stream
    raises(lambda:obj.finalize_async(*args),'same_dbo_streams')
    assert s.event_count==0


for name, function in list(globals().copy().items()):
    if name.startswith('test_'):
        check(name, function)
print(json.dumps({'passed': len(passed), 'groups': passed,
                  'torch_vllm_triton_imported': False,
                  'scope': 'CPU protocol fixtures only; CUDA/collective/math not qualified'}, indent=2))
