"""Record bounded hybrid prefix-cache lookup evidence for AgentX diagnostics."""

from functools import wraps
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

from task4_workload_router.telemetry import configured_directory, request_key

PINS = {
    "kv_cache_manager.py": "a7dc8d3967a1ba8d39af7870d724b4907271da1892a23881cb1158fd500124fa",
    "kv_cache_coordinator.py": "4edb435ce9d6f86b0f4aba974cf5a9062d5f24d19b8a81a15d52ea245812b3bd",
    "single_type_kv_cache_manager.py": "eea9a7398e850afad8513fb0d0aa388e65bef9bf1fc81d42411916fe19b1835b",
}
MAX_ROWS = 192
MIN_GAP = 16384
LONG_PROMPT = 65536
MARKER = "[task4-agentx-kv-lookup] "


def group_metadata(coordinator):
    eagle_groups = {
        group_id
        for _, group_ids, _, drop_eagle in coordinator.attention_groups
        if drop_eagle
        for group_id in group_ids
    }
    return [
        {
            "group": group_id,
            "spec": type(group.kv_cache_spec).__name__,
            "block_size": manager.block_size,
            "sliding_window": getattr(group.kv_cache_spec, "sliding_window", None),
            "prefix_cacheable": group.kv_cache_spec.prefix_cacheable,
            "drop_eagle_block": group_id in eagle_groups,
        }
        for group_id, (group, manager) in enumerate(zip(
            coordinator.kv_cache_config.kv_cache_groups,
            coordinator.single_type_managers,
            strict=True,
        ))
    ]


def with_lookup_observer(manager, rank, write, inspect_boundary=None):
    original = manager.get_computed_blocks
    coordinator = manager.coordinator
    captured = set()
    write_failed = False

    @wraps(original)
    def lookup(request, max_cache_hit_length=None):
        nonlocal write_failed
        result = original(request, max_cache_hit_length)
        _, common, shared_boundary = result
        prompt = request.num_prompt_tokens
        divergent = shared_boundary - common >= MIN_GAP
        long_miss = prompt >= LONG_PROMPT and prompt - common >= MIN_GAP
        if write_failed or len(captured) >= MAX_ROWS or not (divergent or long_miss):
            return result

        key = request_key(request.request_id)
        if key in captured or (not divergent and int(key[:2], 16) % 16):
            return result
        if not manager.prefix_cache_lookup_enabled(request):
            return result

        limit = request.get_max_cache_hit_length(max_cache_hit_length)
        started_ns = time.monotonic_ns()
        _, group_hits = coordinator.find_longest_cache_hit_per_group(request.block_hashes, limit)
        elapsed_ns = time.monotonic_ns() - started_ns
        row = {
            "event": "prefix_lookup",
            "rank": rank,
            "request": key,
            "monotonic_ns": started_ns,
            "prompt_tokens": prompt,
            "max_cache_hit_tokens": limit,
            "common_hit_tokens": common,
            "native_shared_prefix_boundary_tokens": shared_boundary,
            "group_hit_tokens": group_hits,
            "free_blocks": coordinator.block_pool.get_num_free_blocks(),
            "diagnostic_lookup_ns": elapsed_ns,
        }
        if inspect_boundary is not None and divergent:
            row["swa_checkpoint_residency"] = inspect_boundary(request, shared_boundary, limit)
        captured.add(key)
        try:
            write(row)
        except OSError as exc:
            write_failed = True
            print(MARKER + json.dumps({"event": "write_error", "rank": rank,
                                       "error": type(exc).__name__}), file=sys.stderr, flush=True)
        return result

    return lookup


def install(scheduler):
    manager = scheduler.kv_cache_manager
    coordinator = manager.coordinator
    if (not callable(getattr(coordinator, "find_longest_cache_hit_per_group", None))
            or hasattr(manager.get_computed_blocks, "__wrapped__")):
        raise RuntimeError("Expected the native hybrid KV cache manager")
    source = Path(inspect.getsourcefile(type(manager))).resolve()
    if source.name != "kv_cache_manager.py" or any(
        hashlib.sha256((source.parent / name).read_bytes()).hexdigest() != digest
        for name, digest in PINS.items()
    ):
        raise RuntimeError("Unexpected vLLM KV lookup source")

    directory = configured_directory()
    if directory is None:
        raise RuntimeError("KV lookup observer requires the configured scheduler snapshot directory")
    rank = scheduler.parallel_config.data_parallel_rank
    path = directory / f"kv-prefix-lookups-rank-{rank}.jsonl"

    def write(row):
        with path.open("a", encoding="utf-8") as stream:
            print(json.dumps(row, separators=(",", ":")), file=stream)

    inspect_boundary = None
    source_pins = dict(PINS)
    if os.environ.get("TASK4_AGENTX_SWA_RESIDENCY") == "1":
        from . import residency

        inspect_boundary = residency.install_registration_tracker(coordinator)
        source_pins.update(residency.PINS)
    with path.open("x", encoding="utf-8") as stream:
        print(json.dumps({"event": "installed", "rank": rank, "pid": os.getpid(),
                          "groups": group_metadata(coordinator), "max_rows": MAX_ROWS,
                          "source_pins": source_pins,
                          "tracks_swa_registration": inspect_boundary is not None}), file=stream)
    manager.get_computed_blocks = with_lookup_observer(manager, rank, write, inspect_boundary)
    print(MARKER + json.dumps({"event": "installed", "rank": rank,
                               "pid": os.getpid(), "path": str(path)}), flush=True)

