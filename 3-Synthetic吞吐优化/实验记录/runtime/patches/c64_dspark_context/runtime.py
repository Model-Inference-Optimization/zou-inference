"""Next-worker-only overlay; shared sources and captured query graph unchanged."""
from collections import Counter
from functools import wraps
from pathlib import Path
import hashlib
import inspect
import threading

from .policy import plan_overflow

SOURCE_ROOT = Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm')
PINS = {
 'v1/worker/gpu/spec_decode/dflash/speculator.py': '8d817253e260320de95e0bb2a91dcc0083d31c510bfb0161e20a92c06e35d062',
 'v1/worker/gpu/spec_decode/dspark/speculator.py': '3cae81503c36fa99dff7b8aeb76bb022216125a3bddd83d9e5e9809529c666d3',
 'models/deepseek_v4/nvidia/dspark.py': '84b575309b606640b972c5f0a9aec0c47d98fb6f57924e01a3f24eb591b3c3e3',
 'models/deepseek_v4/attention.py': 'f39d64f821baf90832dd6a7dccff6027f44eb3fd2b2ee781faf3e60c8aba0487',
 'models/deepseek_v4/common/ops/cache_utils.py': '7b768172a005067991bda450bad81911adc706bb7ecb77945abcdc99fd2818c6',
 'v1/worker/gpu/input_batch.py': 'ada7b6827bcd5a1df8d7ba855d9d423a073745f3fbde4673417ad203016a4d54',
}
COUNTERS = Counter()
_STATE_LOCK = threading.RLock()
_CALL_LOCKS = {}
_INSTALLED = False


def check_source_pins():
    actual = {rel: hashlib.sha256((SOURCE_ROOT / rel).read_bytes()).hexdigest()
              for rel in PINS}
    if actual != PINS:
        raise RuntimeError('Unqualified DSpark source; candidate remains inactive')
    return actual


def _shape_guard(obj, batch, graph_reqs, last_hidden, aux, rejected, dummy, torch):
    """CPU metadata and tensor metadata only. Never GPU scalar .item/.cpu."""
    if dummy or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        raise ValueError('dummy or capture')
    c = obj.draft_model_config.hf_config
    if (obj._speculator_name != 'DSpark' or c.model_type != 'deepseek_v4'
        or obj.num_speculative_steps != 4 or obj.num_query_per_req != 4
        or obj.enable_adaptive_verification or obj.context_kv_only
        or obj.dcp_size != 1 or getattr(batch, 'pcp', None) is not None
        or c.sliding_window != 128 or c.hidden_size != 4096
        or c.head_dim != 512 or c.num_attention_heads != 64
        or tuple(c.dspark_target_layer_ids) != (40, 41, 42)
        or obj._aux_staging is None or obj.max_num_tokens != 8576
        or not 0 < batch.num_reqs <= graph_reqs <= 32
        or getattr(batch, 'num_admitted_draft_tokens', None) is not None):
        raise ValueError('unqualified config')
    if type(obj.model).__name__ != 'DSparkDeepseekV4ForCausalLM':
        raise ValueError('draft class')
    layers = obj.model.model.layers
    if len(layers) != 3 or any(l.attn.compress_ratio != 1 or l.attn.window_size != 128 for l in layers):
        raise ValueError('nonwindowed draft attention')
    # CPU ndarray ends are an exact mirror, not upper bounds in this fixed K4
    # nonadaptive configuration. Enforce the mirror's length/sum now.
    import numpy as np
    starts = batch.query_start_loc_np
    counts = batch.num_scheduled_tokens
    if (not isinstance(starts, np.ndarray) or starts.ndim != 1
        or starts.dtype.kind not in 'iu' or len(starts) < batch.num_reqs + 1
        or not isinstance(counts, np.ndarray) or counts.ndim != 1
        or counts.dtype.kind not in 'iu' or len(counts) != batch.num_reqs
        or not np.all(starts[batch.num_reqs:] == batch.num_tokens)
        or not np.array_equal(np.diff(starts[:batch.num_reqs + 1]), counts)
        or int(counts.sum()) != batch.num_tokens):
        raise ValueError('CPU boundary mirror')
    # GPUModelRunner pads query_start_loc_np to num_reqs_padded + 1.
    # The real prefix remains exact; padding must repeat the final endpoint.
    starts = starts[:batch.num_reqs + 1]
    logits = getattr(batch, 'cu_num_logits_np', None)
    drafts = getattr(batch, 'num_draft_tokens_per_req', None)
    if (not isinstance(logits, np.ndarray) or logits.ndim != 1
        or len(logits) != batch.num_reqs + 1 or logits.dtype.kind not in 'iu'
        or np.any(np.diff(logits) < 0) or np.any(np.diff(logits) > 5)
        or (drafts is not None and (not isinstance(drafts, np.ndarray)
            or drafts.ndim != 1 or len(drafts) != batch.num_reqs
            or drafts.dtype.kind not in 'iu' or np.any(drafts < 0) or np.any(drafts > 4)))):
        raise ValueError('fixed K4 rejection bound')
    graph_rows = obj._num_graph_context_tokens(graph_reqs)
    p = plan_overflow(starts, num_reqs=batch.num_reqs, num_tokens=batch.num_tokens, graph_prefix=graph_rows)
    device = obj.hidden_states.device
    if device.type != 'cuda' or obj.hidden_states.dtype != torch.bfloat16:
        raise ValueError('qualified BF16 context only')
    def tensor(t, ndim, dtype, rows=None):
        return (isinstance(t, torch.Tensor) and t.device == device and t.dtype == dtype
                and t.ndim == ndim and t.is_contiguous()
                and (rows is None or t.shape[0] >= rows))
    if (not aux or len(aux) != 3
        or any(not tensor(h, 2, torch.bfloat16, batch.num_tokens) or h.shape[1] != 4096 for h in aux)
        or not tensor(obj._aux_staging, 2, torch.bfloat16, graph_rows)
        or obj._aux_staging.shape[1] != 12288
        or not tensor(obj.context_positions, 1, torch.int64, batch.num_tokens)
        or not tensor(obj._context_slot_mappings, 2, torch.int64)
        or obj._context_slot_mappings.shape[1] < batch.num_tokens
        or rejected.device != device or rejected.dtype not in (torch.int32, torch.int64)
        or rejected.ndim != 1 or rejected.shape[0] < batch.num_reqs):
        raise ValueError('context tensor contract')
    gids = obj._layer_group_idx
    groups = obj._context_slot_mappings.shape[0]
    if gids is None or len(gids) != 3 or any(type(i) != int or not 0 <= i < groups for i in gids):
        raise ValueError('layer group mapping')
    # No hidden-state consumer beyond the unchanged graph prefix: exact pinned
    # _prepare_graph_forward reads hidden_states[:graph_rows] only.
    return p


def make_wrapper(native, *, torch_module=None):
    """Dependency injection permits CPU lifecycle tests without importing vLLM."""
    if torch_module is None:
        import torch as torch_module
    torch = torch_module

    @wraps(native)
    def prepare(obj, batch, graph_reqs, last_hidden, aux, rejected, dummy):
        COUNTERS['calls'] += 1
        try:
            p = _shape_guard(obj, batch, graph_reqs, last_hidden, aux, rejected, dummy, torch)
        except (ValueError, AttributeError, TypeError, IndexError):
            COUNTERS['native_fallback'] += 1
            return native(obj, batch, graph_reqs, last_hidden, aux, rejected, dummy)
        # One speculator owns graph prefix/staging; concurrent host entry into the
        # same object is unsafe even natively. Do not interleave our compound prep.
        with _STATE_LOCK:
            lock = _CALL_LOCKS.setdefault(id(obj), threading.Lock())
        if not lock.acquire(blocking=False):
            raise RuntimeError('Concurrent DSpark context preparation on same speculator')
        try:
            device = obj.hidden_states.device
            stream = torch.cuda.current_stream(device)
            # Fresh per-call allocations, retained through consumer and recorded
            # on its stream. No pooled mutable scratch can cross DBO lanes.
            execute_plan(obj, batch, last_hidden, aux, rejected, p, torch, stream)
            COUNTERS['compacted_calls'] += 1
            COUNTERS['native_overflow_rows'] += p.num_tokens - p.graph_prefix
            COUNTERS['compact_overflow_rows'] += len(p.indices)
            COUNTERS['saved_projection_rows'] += p.saved_rows
        finally:
            lock.release()
    return prepare


def execute_plan(obj, batch, last_hidden, aux, rejected, p, torch, stream, *, record_stream=True):
    """Exact candidate tensor work; CPU gate calls with record_stream=False."""
    device = obj.hidden_states.device
    indices = torch.tensor(p.indices, dtype=torch.int64, device=device)
    gathered = [torch.index_select(h, 0, indices) for h in aux]
    cat = torch.cat(gathered, dim=-1)
    context_positions = torch.index_select(obj.context_positions, 0, indices)
    all_slots = torch.index_select(obj._context_slot_mappings, 1, indices)
    slots = [all_slots[i] for i in obj._layer_group_idx]
    # Preserve exact native graph-owned prefix staging. Calling with
    # num_tokens=graph_rows means pinned native implementation does no
    # model combine on the overflow; it only stages prefix and returns.
    obj._store_hidden_states(p.graph_prefix, last_hidden, aux, p.graph_prefix)
    if obj._num_rejected is not None:
        obj._num_rejected[:batch.num_reqs].copy_(rejected[:batch.num_reqs])
    hidden = obj.model.combine_hidden_states(cat)
    obj.model.precompute_and_store_context_kv(hidden, context_positions, slots)
    # Work was enqueued on current stream; allocator must not recycle any
    # input until the original ops consume it. record_stream also makes
    # this explicit if an allocator's creation stream changes later.
    if record_stream:
        for t in [indices, *gathered, cat, context_positions, all_slots, hidden]:
            t.record_stream(stream)

def install():
    global _INSTALLED
    if _INSTALLED:
        return status()
    pins = check_source_pins()
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    native = DFlashSpeculator._prepare_graph_replay
    # Refuse stacking over an unknown previous candidate; imports are pinned too.
    if native.__module__ != 'vllm.v1.worker.gpu.spec_decode.dflash.speculator':
        raise RuntimeError('DSpark graph replay prep already replaced')
    expected = SOURCE_ROOT / 'v1/worker/gpu/spec_decode/dflash/speculator.py'
    if Path(inspect.getsourcefile(native)).resolve() != expected.resolve():
        raise RuntimeError('Unexpected DSpark graph preparation source')
    DFlashSpeculator._prepare_graph_replay = make_wrapper(native)
    _INSTALLED = True
    return {'installed': True, 'source_pins': pins, 'gpu_qualified': False}


def status():
    return {'installed': _INSTALLED, 'counters': dict(COUNTERS),
            'gpu_qualified': False, 'model_quality_established': False,
            'scratch': 'fresh per-call, current-stream lifetime; no pooled state',
            'scope': 'fixed K4 DSpark FULL eager overflow only; native graph prefix'}
