"""Bounded SWA checkpoint membership history for a dedicated diagnostic run."""

import hashlib
import inspect
from pathlib import Path

from vllm.v1.core.kv_cache_utils import get_group_id, make_block_hash_with_group_id, resolve_block_hashes
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

MAX_KEYS = 196608
PINS = {
    "block_pool.py": "30d66bd2ee5c79974e17e883aeaddb19fdc66137d7deddd68211b9ef782ab8f1",
    "kv_cache_utils.py": "406d2204780434ee63a22211f3341a01dd75aa7b775be88f0451c08912ccc47d",
}


def install_registration_tracker(coordinator):
    """Track first registration of each SWA key until a fixed memory limit."""
    groups = {
        group_id: (spec, drop_eagle)
        for spec, ids, manager_class, drop_eagle in coordinator.attention_groups
        if issubclass(manager_class, SlidingWindowManager)
        for group_id in ids
    }
    pool = coordinator.block_pool
    source = Path(inspect.getsourcefile(type(pool))).resolve()
    if (not groups or source.name != "block_pool.py" or len(pool.cached_block_hash_to_block)
            or any(coordinator.single_type_managers[g].block_pool is not pool for g in groups)
            or any(hashlib.sha256((source.parent / name).read_bytes()).hexdigest() != sha256
                   for name, sha256 in PINS.items())):
        raise RuntimeError("Unexpected native sliding-window block pool")

    registered = set()
    saturated = False
    reset_count = 0
    original_insert = pool._insert_block_hash
    original_reset = pool.reset_prefix_cache

    def insert(key, block, num_tokens):
        nonlocal saturated
        original_insert(key, block, num_tokens)
        if not saturated and get_group_id(key) in groups:
            if len(registered) == MAX_KEYS and key not in registered:
                saturated = True
            else:
                registered.add(key)

    def reset():
        nonlocal reset_count, saturated
        succeeded = original_reset()
        if succeeded:
            reset_count += 1
            registered.clear()
            saturated = False
        return succeeded

    pool._insert_block_hash = insert
    pool.reset_prefix_cache = reset

    def inspect_boundary(request, boundary, limit):
        alignment = coordinator._cache_hit_alignment_tokens
        boundary = min(boundary, limit) // alignment * alignment
        if boundary <= 0:
            return {"coverage_complete": not saturated, "reset_count": reset_count, "groups": []}

        summaries = []
        for group_id, (spec, drop_eagle) in sorted(groups.items()):
            hashes = resolve_block_hashes(request.block_hashes, pool.hash_block_size, spec.block_size)
            end = boundary // spec.block_size + int(drop_eagle)
            required = SlidingWindowManager._contiguous_blocks_for_hit(
                spec.sliding_window, spec.block_size, drop_eagle,
            )
            start = max(0, end - required)
            resident = 0
            formerly_registered = 0
            never_registered = 0
            unknown = 0
            for index in range(start, end):
                if index >= len(hashes):
                    unknown += 1
                    continue
                block_hash = hashes[index]
                key = make_block_hash_with_group_id(block_hash, group_id)
                if pool.get_cached_block(block_hash, [group_id]):
                    resident += 1
                elif key in registered:
                    formerly_registered += 1
                elif saturated:
                    unknown += 1
                else:
                    never_registered += 1
            summaries.append({
                "group": group_id,
                "native_boundary_tokens": boundary,
                "resident": resident,
                "absent_after_registration": formerly_registered,
                "not_registered_since_reset": never_registered,
                "unknown": unknown,
            })
        return {"coverage_complete": not saturated, "reset_count": reset_count, "groups": summaries}

    return inspect_boundary

