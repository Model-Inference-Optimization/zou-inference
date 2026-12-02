"""Stdlib-only policy, rank-segment, guards and source-contract qualification."""
from pathlib import Path
from fractions import Fraction
from itertools import product
import dataclasses
import hashlib
import importlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
from c64_rs_pad.policy import Plan, plan

CASE_COUNTS = {}


def mark(name, number=1):
    CASE_COUNTS[name] = CASE_COUNTS.get(name, 0) + number


def independent_contract(counts, **kwargs):
    p = plan(counts, **kwargs)
    assert isinstance(p, Plan)
    n = tuple(counts)
    assert p.counts == n and len(p.offsets) == 5
    assert p.total == sum(n) and p.wire_rows == max(n)
    for rank in range(4):
        assert p.offsets[rank] == sum(n[:rank])
        assert p.offsets[rank + 1] - p.offsets[rank] == n[rank]
    assert p.offsets[-1] == p.total
    assert p.ratio == (0.0 if not p.total else float(Fraction(4 * max(n), sum(n))))
    expected = (all(x > 0 for x in n) and len(set(n)) != 1
                and Fraction(4 * max(n), sum(n)) <= Fraction(23, 20))
    assert p.enabled == expected, (n, p, expected)
    mark("policy_vectors")
    return p


# Full small Cartesian space includes all zero/rank-empty/uniform/uneven vectors.
for counts in product(range(13), repeat=4):
    independent_contract(counts)
    mark("exhaustive_small_vectors")

# Full Cartesian boundary coverage exercises exactly the approved row ceiling,
# q5 decode boundaries, B2/B4 mixed sizes, odd sizes and asymmetric order.
BOUNDARIES = (0, 1, 2, 5, 70, 75, 80, 145, 150, 155, 160, 2040,
              2080, 2090, 2120, 4170, 4175, 8260, 8270, 17151, 17152)
for counts in product(BOUNDARIES, repeat=4):
    independent_contract(counts)
    mark("cartesian_boundary_vectors")

requested = ((4175,4175,4175,4170), (8270,8270,8270,8260),
             (80,75,70,75), (160,155,150,145), (2120,2080,2090,2040))
for counts in requested:
    assert independent_contract(counts).enabled
    mark("requested_enabled_vectors")
assert not independent_contract((64,64,64,4096)).enabled
assert independent_contract((23,19,19,19)).enabled  # Exactly 1.15.
assert not independent_contract((23,19,19,18)).enabled
mark("ratio_threshold_vectors", 2)


def independent_pack_reduce_case(counts):
    """Reference from source-rank labels, independent of kernel offsets.

    Build compact source data as (destination, local_row, contributor) labels;
    pack with list sections, then simulate native equal-width SUM. Establish
    destination identity by reading labels instead of using production offsets.
    """
    p = plan(counts)
    width = max(counts)
    compact = []
    for contributor in range(4):
        rows = []
        for destination, size in enumerate(counts):
            for local in range(size):
                # Distinct signed integer channels expose swapped destinations,
                # omitted or duplicate contributors and offsets off by one.
                value = (destination + 1) * 100000 + local * 17 + contributor * 11
                rows.append((destination, local, value))
        compact.append(rows)
    all_padded = []
    for rows in compact:
        padded = [None] * (4 * width)
        for destination in range(4):
            group = [item for item in rows if item[0] == destination]
            assert len(group) == counts[destination]
            for slot in range(width):
                target = destination * width + slot
                padded[target] = group[slot][2] if slot < len(group) else 0
        assert None not in padded
        all_padded.append(padded)
    reduced = [sum(column) for column in zip(*all_padded)]
    for rank in range(4):
        owned = reduced[rank * width:(rank + 1) * width]
        assert len(owned) == width
        expected = [4 * ((rank + 1) * 100000 + row * 17) + 66
                    for row in range(counts[rank])]
        assert owned[:counts[rank]] == expected
        assert owned[counts[rank]:] == [0] * (width - counts[rank])
        # Separate compact-location oracle verifies reported prefix offsets.
        for local in range(counts[rank]):
            item = compact[0][p.offsets[rank] + local]
            assert item[:2] == (rank, local)
        mark("rank_mapping_segments")
    assert all(sum(counts) == len(rows) for rows in compact)
    mark("mapping_vectors")


for counts in product(range(6), repeat=4):
    independent_pack_reduce_case(counts)
for counts in requested + ((64,64,64,4096), (17152,17151,17150,17149),
                          (0,17152,17152,17152), (1,1,1,1)):
    independent_pack_reduce_case(counts)

# Every optional entry guard must preserve the original fallback branch. A
# per-rank branch decision may depend only on agreed counts and common flags.
qualified = (4175, 4175, 4175, 4170)
guards = (
    ({"hidden":0}, "unsupported_hidden"),
    ({"hidden":4095}, "unsupported_hidden"),
    ({"hidden":4097}, "unsupported_hidden"),
    ({"dtype":"float16"}, "unsupported_dtype"),
    ({"dtype":"bf16"}, "unsupported_dtype"),
    ({"dtype":None}, "unsupported_dtype"),
    ({"contiguous":False}, "noncontiguous"),
    ({"dim":1}, "unsupported_dim"),
    ({"dim":-1}, "unsupported_dim"),
    ({"capturing":True}, "capturing"),
    ({"world_size":1}, "unsupported_world"),
    ({"world_size":2}, "unsupported_world"),
    ({"world_size":8}, "unsupported_world"),
)
for options, reason in guards:
    p = plan(qualified, **options)
    assert not p.enabled and p.reason == reason
    assert p.counts == qualified and p.total == sum(qualified)
    mark("unsupported_guard_cases")
for counts in requested + ((0,0,0,0), (0,80,75,70), (80,80,80,80), (64,64,64,4096)):
    decisions = [plan(counts) for _rank in range(4)]
    assert all(p == decisions[0] for p in decisions)
    mark("all_rank_same_branch_cases")

invalid = (None, 1, "1234", (), (1,), (1,2,3), (1,2,3,4,5),
           (-1,1,1,1), (1,-1,1,1), (1,1,17153,1), (17153,17153,17153,17153),
           (2**63,1,1,1), (float("inf"),1,1,1), (float("nan"),1,1,1),
           (1.0,1,1,1), (True,1,1,1), ("1",1,1,1))
for counts in invalid:
    try:
        plan(counts)
    except ValueError:
        pass
    else:
        raise AssertionError(("invalid counts accepted", counts))
    mark("invalid_count_cases")
for capacity in (0,-1,17153,2**63,True,1.0,None):
    try:
        plan((1,1,1,1), max_local_rows=capacity)
    except ValueError:
        pass
    else:
        raise AssertionError(("invalid capacity accepted", capacity))
    mark("invalid_capacity_cases")
for capacity in (1,2,80,8576,17151,17152):
    assert plan((capacity,) * 4, max_local_rows=capacity).wire_rows == capacity
    try:
        plan((capacity + 1,1,1,1), max_local_rows=capacity)
    except ValueError:
        pass
    else:
        raise AssertionError(("capacity overflow accepted",capacity))
    mark("explicit_capacity_cases")
assert plan(iter(qualified)).counts == qualified
try:
    plan(qualified).total = 0
except dataclasses.FrozenInstanceError:
    pass
else:
    raise AssertionError("plan is mutable")
mark("input_and_immutability_cases", 2)

# Recompute every original source digest if the saved project manifest exists.
original_manifest = ROOT / "records/original-source-manifest.json"
original_files = 0
if original_manifest.exists():
    original = json.loads(original_manifest.read_text())
    for row in original["files"]:
        assert hashlib.sha256((ROOT / row["file"]).read_bytes()).hexdigest() == row["sha256"]
        original_files += 1

# Parent creates the final source contract. Don't fail a concurrently constructed
# package merely because it is not present yet; report explicitly if not checked.
contract_checked = False
contract_result = None
if (HERE / "source-manifest.json").exists():
    from c64_rs_pad import source_contract
    contract_result = source_contract.verify_sources()
    contract_checked = True

for name in tuple(sys.modules):
    assert name.split(".",1)[0] not in {"torch","triton","cuda","cupy"}, name

result = dict(passed=True, CPU_only=True, GPU_qualified=False,
              imports_device_libraries=False, policy="rs-only-eager-nearuniform-dp4-bf16",
              sum_operation_guard="required from collective caller; not a policy argument",
              counts=CASE_COUNTS, original_source_files_unchanged=original_files,
              source_contract_checked=contract_checked,
              source_contract_result=contract_result,
              source_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                             for name in ("policy.py","verify_cpu.py")})
destination = HERE / "cpu-evidence.json"
with destination.open("x") as handle:
    json.dump(result, handle, indent=2)
print(json.dumps(result, indent=2))
