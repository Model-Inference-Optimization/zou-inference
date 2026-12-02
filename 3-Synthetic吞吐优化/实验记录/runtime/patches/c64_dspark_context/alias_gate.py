"""Parent-invoked GPU qualification of the real packed cross-group alias layout.

Import and verify_structure_cpu do not import torch or initialize CUDA. The
qualification writes only fresh private backing storage, never model caches.
"""
from pathlib import Path
from types import SimpleNamespace as S
import ast
import datetime
import hashlib
import json
import os
import time
import traceback

from . import runtime
from .policy import plan_overflow, visible_context_indices

GROUPS = (1, 0, 1)
OFFSETS = (786240, 823680, 823680)
STRIDES = (1002240, 584, 1)
BLOCK_SIZE = 64
WIDTH = 584
PAGE_BYTES = BLOCK_SIZE * WIDTH
LAYER_STRIDE = OFFSETS[1] - OFFSETS[0]
SENTINEL = 0x5A
OUTPUT_ROOT = Path(__file__).resolve().parents[3] / 'results/context-alias-gate-001'


def fixture_plan(lengths, rejected):
    """CPU-only unique blockpool IDs and exact V4 physical-write intervals."""
    if len(lengths) != len(rejected) or not lengths:
        raise ValueError('Invalid fixture request counts')
    bounds = [0]
    for n, r in zip(lengths, rejected):
        if type(n) is not int or n <= 0 or type(r) is not int or not 0 <= r <= min(4, n - 1):
            raise ValueError('Invalid fixture request bounds')
        bounds.append(bounds[-1] + n)
    # One shared allocator, including inactive/evicted slots: groups never own
    # the same positive block ID. Reserve blocks0/1 and the last block as guards.
    nextblock = 2
    group_slots = []
    group_blocks = []
    for gid in range(2):
        slots = []
        owned = set()
        for i, (n, r) in enumerate(zip(lengths, rejected)):
            offset = (73 + i * 37 + gid * 7) % BLOCK_SIZE
            count = (offset + n + BLOCK_SIZE - 1) // BLOCK_SIZE
            owned.update(range(nextblock, nextblock + count))
            local = [nextblock * BLOCK_SIZE + offset + j for j in range(n)]
            # Match existing gate: preserve only the last256 accepted rows;
            # rejection suffix and evicted older rows are PAD_SLOT_ID.
            local[:max(0, n - r - 256)] = [-1] * max(0, n - r - 256)
            if r:
                local[n-r:] = [-1] * r
            slots.extend(local)
            nextblock += count + 1
        group_slots.append(tuple(slots))
        group_blocks.append(tuple(sorted(owned)))
    if set(group_blocks[0]) & set(group_blocks[1]):
        raise AssertionError('Cross-group blockpool collision')
    return dict(bounds=tuple(bounds), group_slots=tuple(group_slots),
                group_blocks=tuple(group_blocks), blocks=nextblock + 1)


def physical_intervals(slots, layer):
    """Every byte the native packed V4 insertion may write for these slots."""
    intervals = []
    for slot in slots:
        if slot < 0:
            continue
        block, pos = divmod(slot, BLOCK_SIZE)
        base = OFFSETS[layer] + block * STRIDES[0]
        intervals.extend(((base + pos * 576, base + (pos + 1) * 576),
                          (base + BLOCK_SIZE * 576 + pos * 8,
                           base + BLOCK_SIZE * 576 + (pos + 1) * 8)))
    return intervals


def _merged(intervals):
    merged = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return merged


def _native_methods():
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as module
    return {name: getattr(module.DFlashSpeculator, name) for name in
            ('_prepare_graph_replay', '_store_hidden_states', '_precompute_context_kv',
             '_prepare_graph_forward', '_num_graph_context_tokens')}


def _private_model(spec, caches):
    """Bind actual unmodified model methods to private descriptor-only shells."""
    inner = spec.model.model
    layers = []
    for layer, cache in zip(inner.layers, caches, strict=True):
        a = layer.attn
        fake = S(swa_cache_layer=S(kv_cache=cache, block_size=BLOCK_SIZE),
                 rotary_emb=a.rotary_emb, n_local_heads=a.n_local_heads,
                 head_dim=a.head_dim, padded_heads=a.padded_heads, eps=a.eps,
                 kv_norm=a.kv_norm)
        layers.append(S(attn=fake))
    private_inner = S(layers=layers, context_wkv_proj=inner.context_wkv_proj,
                      num_dspark_layers=inner.num_dspark_layers, config=inner.config)
    private_inner.precompute_and_store_context_kv = (
        type(inner).precompute_and_store_context_kv.__get__(private_inner))
    private = S(model=private_inner)
    private.precompute_and_store_context_kv = (
        type(spec.model).precompute_and_store_context_kv.__get__(private))
    # This is a read-only actual-weight call and does not access any cache.
    private.combine_hidden_states = spec.model.combine_hidden_states
    return private


def _validate_descriptors(spec, torch):
    if tuple(spec._layer_group_idx) != GROUPS:
        raise RuntimeError('Actual layer-group mapping differs from qualified alias fixture')
    descriptors = []
    ptrs = []
    storage_ptrs = []
    for li, layer in enumerate(spec.model.model.layers):
        a = layer.attn
        c = a.swa_cache_layer.kv_cache
        if (c.dtype != torch.uint8 or c.ndim != 3 or tuple(c.shape[1:]) != (64, 584)
                or tuple(c.stride()) != STRIDES or c.storage_offset() != OFFSETS[li]
                or a.swa_cache_layer.block_size != BLOCK_SIZE):
            raise RuntimeError('Actual packed alias cache descriptor differs from fixture')
        ptrs.append(c.data_ptr())
        storage_ptrs.append(c.untyped_storage().data_ptr())
        descriptors.append(dict(shape=list(c.shape), stride=list(c.stride()),
                                storage_offset=c.storage_offset(), data_ptr=c.data_ptr()))
    if len(set(storage_ptrs)) != 1 or ptrs[1] != ptrs[2] or ptrs[1] - ptrs[0] != LAYER_STRIDE:
        raise RuntimeError('Actual cross-group backing alias differs from fixture')
    return descriptors, tuple(ptrs), tuple(storage_ptrs)


def _unchanged_outside(torch, backing, intervals):
    allowed = torch.zeros(backing.shape, dtype=torch.bool, device=backing.device)
    for lo, hi in _merged(intervals):
        allowed[lo:hi] = True
    ok = bool(torch.all((backing == SENTINEL) | allowed))
    changed = int(torch.count_nonzero(backing != SENTINEL))
    return ok, changed


def _run(worker, *, generations=2, _progress=None):
    import torch
    from vllm.config import set_current_vllm_config
    from .gpu_gate import _error, packed_v4_rows, decode_packed_v4_rows
    if generations not in (1, 2):
        raise ValueError('Bounded gate requires one or two changed generations')
    runtime.check_source_pins()
    if runtime.status()['installed']:
        raise RuntimeError('Context candidate must remain OFF during qualification')
    runner = worker.model_runner
    spec = runner.speculator
    if (type(spec).__name__ != 'DSparkSpeculator'
            or type(spec.model).__name__ != 'DSparkDeepseekV4ForCausalLM'
            or len(spec.model.model.layers) != 3
            or spec.num_speculative_steps != 4 or spec.num_query_per_req != 4
            or spec.enable_adaptive_verification or spec.dcp_size != 1
            or spec.context_kv_only or spec._aux_staging is None
            or getattr(runner.parallel_config, 'tensor_parallel_size', None) != 1):
        raise RuntimeError('Expected actual fixed K4 TP1 DSpark worker')
    cfg = spec.draft_model_config.hf_config
    if (cfg.sliding_window != 128 or cfg.hidden_size != 4096 or cfg.head_dim != 512
            or cfg.num_attention_heads != 64 or tuple(cfg.dspark_target_layer_ids) != (40, 41, 42)
            or any(l.attn.compress_ratio != 1 or l.attn.window_size != 128 for l in spec.model.model.layers)):
        raise RuntimeError('Expected exact SW128 three-layer draft configuration')
    device = spec.hidden_states.device
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '0,1,2,3' or device.type != 'cuda'
            or device.index not in (0, 1, 2, 3) or spec.hidden_states.dtype != torch.bfloat16):
        raise RuntimeError('Alias qualification limited to initialized owned GPU0-3')
    descriptors, production_ptrs, production_storage = _validate_descriptors(spec, torch)
    if _progress is not None:
        _progress['actual_alias_descriptors'] = descriptors
    native = _native_methods()
    records = []
    if _progress is not None:
        _progress['cases'] = records
    started = time.monotonic()
    gen = torch.Generator(device=device)
    gen.manual_seed(16421 + device.index)
    stream = torch.cuda.current_stream(device)
    fixtures = ((4100,), (5, 4100, 5), (4100, 4100, 5, 5))
    with torch.inference_mode(), set_current_vllm_config(runner.vllm_config):
      for lengths in fixtures:
        reqs = len(lengths)
        total = sum(lengths)
        prefix = native['_num_graph_context_tokens'](S(num_speculative_steps=4, max_num_tokens=8576), reqs)
        for rejection in (0, 4):
          rejected = [min(rejection, n - 1) for n in lengths]
          fp = fixture_plan(lengths, rejected)
          p = plan_overflow(fp['bounds'], num_reqs=reqs, num_tokens=total, graph_prefix=prefix)
          visible = sorted(visible_context_indices(fp['bounds'], rejected))
          nbytes = max(OFFSETS) + (fp['blocks'] - 1) * STRIDES[0] + PAGE_BYTES + 4096
          backings = [torch.empty(nbytes, dtype=torch.uint8, device=device) for _ in range(2)]
          caches = [[torch.as_strided(b, (fp['blocks'], 64, 584), STRIDES, storage_offset=o)
                     for o in OFFSETS] for b in backings]
          for b, cs in zip(backings, caches):
              if b.untyped_storage().data_ptr() in production_storage:
                  raise RuntimeError('Private backing aliases production storage')
              if cs[1].data_ptr() != cs[2].data_ptr() or cs[1].data_ptr() - cs[0].data_ptr() != LAYER_STRIDE:
                  raise RuntimeError('Private alias fixture was not constructed exactly')
          allslots = torch.tensor(fp['group_slots'], dtype=torch.int64, device=device)
          slots_copy = allslots.clone()
          expected_native = [iv for li, gid in enumerate(GROUPS)
                             for iv in physical_intervals(fp['group_slots'][gid], li)]
          candidate_rows = sorted(set(range(prefix)) | set(p.indices))
          expected_candidate = [iv for li, gid in enumerate(GROUPS)
                                for iv in physical_intervals([fp['group_slots'][gid][j]
                                                             for j in candidate_rows], li)]
          previous_visible = None
          for generation in range(generations):
            for b in backings:
                b.fill_(SENTINEL)
            aux = [torch.randn((total,4096), dtype=torch.bfloat16, device=device, generator=gen)
                   for _ in range(3)]
            copies = [a.clone() for a in aux]
            positions = torch.cat([torch.arange(73 + i*37 + generation*13,
                73 + i*37 + generation*13 + n, dtype=torch.int64, device=device)
                for i, n in enumerate(lengths)])
            positions_copy = positions.clone()
            captured = [{}, {}]
            def make_obj(side):
                private = _private_model(spec, caches[side])
                actual_combine = private.combine_hidden_states
                def combine(x):
                    out = actual_combine(x)
                    captured[side]['main'] = out.clone()
                    return out
                private.combine_hidden_states = combine
                obj = S(hidden_states=torch.full((total,4096), float('nan'), dtype=torch.bfloat16, device=device),
                    _aux_staging=torch.full((prefix,12288), float('nan'), dtype=torch.bfloat16, device=device),
                    _num_rejected=torch.full((reqs,), -17, dtype=torch.int32, device=device),
                    _context_slot_mappings=allslots, context_positions=positions,
                    _layer_group_idx=list(GROUPS), num_speculative_steps=4, max_num_tokens=8576,
                    target_input_buffers=S(query_start_loc=torch.tensor(fp['bounds'], dtype=torch.int32, device=device)),
                    supports_decode_metadata_update=False, model=private, prepare_context_anchor=lambda *x: None)
                for name in ('_store_hidden_states', '_precompute_context_kv', '_num_graph_context_tokens'):
                    setattr(obj, name, native[name].__get__(obj))
                return obj
            ref, cand = make_obj(0), make_obj(1)
            batch = S(num_reqs=reqs, num_tokens=total)
            rejects = torch.tensor(rejected, dtype=torch.int32, device=device)
            native['_prepare_graph_replay'](ref, batch, reqs, None, aux, rejects, False)
            ref_overflow = captured[0]['main'].clone()
            runtime.execute_plan(cand, batch, None, aux, rejects, p, torch, stream)
            cand_overflow = captured[1]['main'].clone()
            # Preserve native ordering: all three overflow inserts, followed by
            # all three graph-prefix inserts. The actual graph canary is later.
            native['_prepare_graph_forward'](ref, reqs, None)
            native['_prepare_graph_forward'](cand, reqs, None)
            torch.cuda.synchronize(device)
            if (not torch.equal(ref._aux_staging, cand._aux_staging)
                    or not torch.equal(ref._num_rejected, cand._num_rejected)):
                raise RuntimeError('Native graph prefix/rejection state changed')
            if (any(not torch.equal(a, b) for a, b in zip(aux, copies))
                    or not torch.equal(positions, positions_copy) or not torch.equal(allslots, slots_copy)):
                raise RuntimeError('Immutable target aux/positions/group slots changed')
            idx = torch.tensor([x-prefix for x in p.indices], dtype=torch.int64, device=device)
            projection = _error(torch, torch.index_select(ref_overflow, 0, idx), cand_overflow)
            if not projection['finite'] or projection['relative_l2'] > 0.005 or projection['cosine'] < 0.99998:
                raise RuntimeError('Alias main projection numerical screen failed: ' + json.dumps(projection))
            errors = []
            current_visible = []
            for li, gid in enumerate(GROUPS):
                touched = [fp['group_slots'][gid][i] for i in visible if fp['group_slots'][gid][i] >= 0]
                ti = torch.tensor(touched, dtype=torch.int64, device=device)
                va = packed_v4_rows(torch, caches[0][li], ti, BLOCK_SIZE)
                vb = packed_v4_rows(torch, caches[1][li], ti, BLOCK_SIZE)
                # The eighth scale byte is written as0 by native V4. Prove
                # every compared visible slot was inserted, not two sentinels.
                if not bool((va[:,583] == 0).all()) or not bool((vb[:,583] == 0).all()):
                    raise RuntimeError('Visible packed cache row was not inserted')
                if previous_visible is not None and torch.equal(previous_visible[li], vb):
                    raise RuntimeError('Changed generation reused stale visible cache')
                current_visible.append(vb.clone())
                e = _error(torch, decode_packed_v4_rows(torch, va), decode_packed_v4_rows(torch, vb))
                e.update(layer=li, group=gid, visible_slots=len(touched), byte_equal=bool(torch.equal(va, vb)))
                if not e['finite'] or e['relative_l2'] > 0.03 or e['cosine'] < 0.999:
                    raise RuntimeError('Alias visible packed cache numerical screen failed: ' + json.dumps(e))
                errors.append(e)
            previous_visible = current_visible
            guard = [_unchanged_outside(torch, backings[0], expected_native),
                     _unchanged_outside(torch, backings[1], expected_candidate)]
            if not all(item[0] for item in guard):
                raise RuntimeError('Private backing changed outside exact packed payload/scale writes')
            records.append(dict(lengths=list(lengths), rejected=rejected, generation=generation,
                saved_projection_rows=p.saved_rows, projection=projection, cache=errors,
                shared_private_backing=True, groups=list(GROUPS), block_sets_disjoint=True,
                prefix_after_overflow=True, immutable_inputs=True, untouched_bytes_unchanged=True,
                changed_bytes=[item[1] for item in guard]))
    torch.cuda.synchronize(device)
    after, after_ptrs, after_storage = _validate_descriptors(spec, torch)
    if after_ptrs != production_ptrs or after_storage != production_storage or after != descriptors:
        raise RuntimeError('Production cache descriptors changed')
    return dict(passed=True, cases=records, actual_weight_projection=True, actual_native_model_methods=True,
        actual_rope_quant_cache_insert=True, actual_alias_layout=True, private_backing_only=True,
        production_cache_mutation=False, actual_cache_descriptors=descriptors,
        actual_query_graph_qualified=False, draft_ids_qualified=False, model_quality_established=False,
        elapsed_seconds=time.monotonic()-started,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def run(worker, *, generations=2):
    """Explicit parent RPC on a fresh idle owned worker; exclusive evidence."""
    rank = worker.model_runner.speculator.hidden_states.device.index
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0,1,2,3' or rank not in (0,1,2,3):
        raise RuntimeError('Alias qualification limited to owned physical GPU0-3')
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT_ROOT / f'rank{rank}.json'
    if target.exists():
        raise RuntimeError('Alias qualification evidence already exists')
    with (OUTPUT_ROOT / f'rank{rank}.claim.json').open('x') as f:
        json.dump(dict(rank=rank, pid=os.getpid(), generations=generations,
                       utc=datetime.datetime.now(datetime.timezone.utc).isoformat()), f, indent=2)
    progress = {}
    result = None
    try:
        result = _run(worker, generations=generations, _progress=progress)
        result.update(physical_gpu=rank, rank_evidence=str(target))
        return result
    except BaseException as exc:
        result = dict(passed=False, physical_gpu=rank, error_type=type(exc).__name__,
                      error=str(exc), traceback=traceback.format_exc(), partial=progress,
                      model_quality_established=False)
        raise
    finally:
        with target.open('x') as f:
            json.dump(result, f, indent=2)


def verify_structure_cpu():
    """Independent interval/alias qualification without torch or CUDA."""
    tested = 0
    for lengths in ((1,), (5,), (127,), (128,), (129,), (132,), (256,), (4100,),
                    (5,4100,5), (4100,4100,5,5)):
      for rejection in range(5):
        rejected = [min(rejection,n-1) for n in lengths]
        p = fixture_plan(lengths, rejected)
        assert not set(p['group_blocks'][0]) & set(p['group_blocks'][1])
        layer_ranges = []
        for li, gid in enumerate(GROUPS):
            intervals = sorted(physical_intervals(p['group_slots'][gid], li))
            assert all(0 <= lo < hi for lo, hi in intervals)
            assert all(a[1] <= b[0] for a,b in zip(intervals, intervals[1:]))
            layer_ranges.extend((lo,hi,li) for lo,hi in intervals)
        ordered = sorted(layer_ranges)
        assert all(a[1] <= b[0] for a,b in zip(ordered,ordered[1:])), 'Alias write collision'
        # Equivalent bases for layers1/2 are safe solely because owned positive
        # block IDs are disjoint. Layer spacing includes64 padding bytes beyond
        # the64*584 packed payload; that gap must also stay untouched.
        assert OFFSETS[1] == OFFSETS[2] and LAYER_STRIDE == PAGE_BYTES + 64
        tested += 1
    tree = ast.parse(Path(__file__).read_text())
    forbidden = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                if isinstance(t, ast.Attribute) and t.attr in ('kv_cache','hidden_states','_aux_staging','_num_rejected'):
                    forbidden.append(ast.unparse(t))
    assert not forbidden, forbidden
    assert tuple(GROUPS) == (1,0,1) and STRIDES == (1002240,584,1)
    return dict(passed=True, fixture_cases=tested, torch_imported=False,
                cuda_initialized=False, alias_collisions=0,
                production_descriptor_assignments=forbidden,
                limitation='CPU layout/structure only; GPU, graph and draft IDs not qualified')
