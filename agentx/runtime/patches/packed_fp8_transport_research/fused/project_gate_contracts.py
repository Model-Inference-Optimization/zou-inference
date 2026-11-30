"""Versioned project numerical contract, independent of the old strict gate.

Imports are CPU-only. Nothing here changes production math or legacy tolerances.
"""
from __future__ import annotations
import math
from .chain_contracts import TOLERANCE as LEGACY_LIMITS

PROJECT_LIMITS = {"relative_l2_max": 0.03, "cosine_min": 0.999}
THRESHOLD_SOURCE = "runtime/patches/agrs_fp8_research/probe_distributed_fp8.py:assert_metrics"

def assert_project_metrics(result):
    """Exactly the established project limits; no noise-dependent widening."""
    if not result["finite"]:
        raise AssertionError({"reason": "nonfinite reference/candidate", **result})
    if not all(math.isfinite(result[key]) for key in ("relative_l2", "cosine")):
        raise AssertionError({"reason": "nonfinite metric", **result})
    if result["relative_l2"] > PROJECT_LIMITS["relative_l2_max"] or result["cosine"] < PROJECT_LIMITS["cosine_min"]:
        raise AssertionError({"reason": "project numerical limit", "limits": PROJECT_LIMITS, **result})
    return result

def numerical(torch, reference, actual):
    """Same L2/cosine definition as the project gate, plus diagnostics."""
    if reference.shape != actual.shape or reference.dtype != actual.dtype:
        raise AssertionError("MoE/RS output dtype or shape differs")
    if reference.numel() == 0:
        return {"finite": True, "relative_l2": 0.0, "cosine": 1.0,
                "empty_rank": True, "max_abs": 0.0, "relative_max": 0.0,
                "legacy_strict_pass": True, "bit_exact": True}
    a, b = reference.float(), actual.float()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    zero = not torch.count_nonzero(a).item() and not torch.count_nonzero(b).item()
    delta = a - b
    result = {
        "finite": finite,
        "relative_l2": float(delta.norm() / a.norm().clamp_min(1e-8)),
        "cosine": 1.0 if zero else float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)),
        "max_abs": float(delta.abs().max()),
        "relative_max": float(delta.abs().max() / a.abs().max().clamp_min(1e-30)),
        "bit_exact": bool(torch.equal(reference.view(torch.uint8), actual.view(torch.uint8))),
    }
    result["legacy_strict_pass"] = bool(
        finite and result["relative_l2"] <= LEGACY_LIMITS["relative_l2"]
        and result["cosine"] >= LEGACY_LIMITS["cosine"]
        and result["relative_max"] <= LEGACY_LIMITS["relative_max"])
    return assert_project_metrics(result)

def one_active_recipe(rows, rank, seed, lane):
    """Distinct expert IDs; a changing active slot and owner for every row."""
    if rows < 0 or rank not in range(4) or lane not in (0, 1):
        raise ValueError("invalid four-rank/two-lane route geometry")
    ids, weights, owners = [], [], []
    for row in range(rows):
        slots = [(row * 11 + rank * 17 + seed + lane * 53 + col * 37) % 256 for col in range(6)]
        active = (row + rank + seed + lane) % 6
        # Decouple owner from slot parity so every rank is exercised.
        owner = (row + rank + seed + lane) % 4
        selected = ((row * 7 + seed + lane * 13) % 64) * 4 + owner
        others = {v for col, v in enumerate(slots) if col != active}
        while selected in others: selected = (selected + 4) % 256
        slots[active] = selected
        route = [0.0] * 6
        route[active] = 1.0
        ids.append(slots); weights.append(route); owners.append(slots[active] % 4)
    return ids, weights, owners

def padding_ranges(layout):
    fields = [(0, layout.hidden),
              (layout.scale_offset, layout.scale_offset + layout.hidden // 32),
              (layout.weight_offset, layout.weight_offset + layout.topk * 4),
              (layout.id_offset, layout.id_offset + layout.topk * layout.id_bytes)]
    gaps = []
    end = 0
    for start, stop in fields:
        if start > end: gaps.append((end, start))
        end = stop
    if end < layout.row_bytes: gaps.append((end, layout.row_bytes))
    return gaps

def byte_accounting(layout):
    raw = layout.hidden + layout.hidden // 32 + layout.topk * (4 + layout.id_bytes)
    return {"field_bytes_per_row": raw, "packet_bytes_per_row": layout.row_bytes,
            "padding_bytes_per_row": layout.row_bytes - raw,
            "padding_fraction": (layout.row_bytes - raw) / raw,
            "native_logical_field_collectives": 4, "packet_logical_collectives": 1,
            "nonuniform_dp4_native_broadcast_submissions": 16,
            "nonuniform_dp4_packet_broadcast_submissions": 4,
            "physical_NCCL_kernel_reduction_claimed": False,
            "throughput_improvement_measured": False}

def noise_summary(comparisons):
    """No pass/fail decision from noise ratios; numerical limits never move."""
    out = {}
    for stage in ("partial", "rs_output"):
        by_kind = {}
        for kind in ("native_self", "candidate_self", "cross_path", "graph_eager"):
            values = [lane[stage] for row in comparisons if row["kind"] == kind for lane in row["lanes"]]
            if not values: continue
            by_kind[kind] = {
                "count": len(values),
                "relative_l2_min": min(v["relative_l2"] for v in values),
                "relative_l2_max": max(v["relative_l2"] for v in values),
                "cosine_min": min(v["cosine"] for v in values),
                "max_abs": max(v["max_abs"] for v in values),
                "legacy_strict_failures": sum(not v["legacy_strict_pass"] for v in values),
            }
        if "native_self" in by_kind and "cross_path" in by_kind:
            denom = by_kind["native_self"]["relative_l2_max"]
            cross = by_kind["cross_path"]["relative_l2_max"]
            by_kind["cross_to_native_self_max_l2_ratio"] = cross / denom if denom else (0.0 if not cross else None)
        out[stage] = by_kind
    out["interpretation"] = "diagnostic; inspect amplification and systematic bias before limited admission"
    return out

def validate_complete(records, expected_keys):
    if len(records) != 4:
        raise AssertionError("four ranks must complete")
    expected = set(expected_keys)
    for rank, rows in enumerate(records):
        got = [row["case_key"] for row in rows]
        if len(got) != len(set(got)) or set(got) != expected:
            raise AssertionError({"rank": rank, "missing_or_duplicate_cases": got})
        if any(row["rank"] != rank or not row["checks_passed"] for row in rows):
            raise AssertionError("rank or status mismatch")
    return True
