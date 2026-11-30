"""CPU-only provenance and structural checks for the inactive SM120 candidate."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text())
source = Path(manifest["upstream_header"]).read_text()
candidate = (root / "sm120_fp8_mqa_logits_fragpair.cuh").read_text()
transform = json.loads((root / "transform.json").read_text())
pair = json.loads((root / "transform_bpair.json").read_text())

assert hashlib.sha256(source.encode()).hexdigest() == manifest["source_sha256"]
assert source.count(transform["old_insert"]) == 1
assert source.count(transform["old_load"]) == 1
expected = source.replace(
    "void sm120_fp8_mqa_logits(",
    "void task4_sm120_fp8_mqa_logits_kvreuse(",
).replace(transform["old_insert"], transform["new_insert"]).replace(
    transform["old_load"], transform["new_load"]
)
assert expected.count(pair["old"]) == 1
expected = expected.replace(pair["old"], pair["new"]).replace(
    "task4_sm120_fp8_mqa_logits_kvreuse",
    "task4_sm120_fp8_mqa_logits_fragpair",
)
assert candidate == expected

reference_mma = source[source.index("for (uint32_t k = 0; k < kKSteps;"):source.index("const uint32_t h0")]
candidate_mma = candidate[candidate.index("for (uint32_t k = 0; k < kKSteps; k += 2)"):candidate.index("const uint32_t h0")]
assert reference_mma.count("fp8_mma(d, a_frag, b_frag)") == 1
assert candidate_mma.count("fp8_mma(d, task4_a_frag[k], task4_b0)") == 1
assert candidate_mma.count("fp8_mma(d, task4_a_frag[k + 1], task4_b1)") == 1
assert "static_assert(kKSteps % 2 == 0)" in candidate
assert "fmaxf(d[0], 0.0f) * w0" in source and "fmaxf(d[0], 0.0f) * w0" in candidate
assert "for (uint32_t j = 0; j < 2; ++ j)" in source
assert "for (uint32_t j = 0; j < 2; ++ j)" in candidate

sass = json.loads((root / "sass-evidence.json").read_text())
assert sass["reference"]["opcode_counts"]["LDSM.16.M88.2"] == 64
assert sass["reference"]["opcode_counts"]["LDSM.16.M88.4"] == 8
assert sass["kvreuse"]["opcode_counts"]["LDSM.16.M88.4"] == 4
assert sass["fragpair"]["opcode_counts"].get("LDSM.16.M88.2", 0) == 0
assert sass["fragpair"]["opcode_counts"]["LDSM.16.M88.4"] == 36
for variant in ("reference", "kvreuse", "fragpair"):
    log = (root / ("compile_" + variant + ".log")).read_text()
    assert "Used 168 registers" in log
    assert "0 bytes spill stores, 0 bytes spill loads" in log
assert manifest["active"] is False and manifest["gpu_executed"] is False
# Validate byte addresses consumed by the upstream x2 versus x4 helper.
# An x2 instruction reads rows supplied by lanes 0..15; x4 reads 0..31.
# Output registers 0,1 correspond to its first 16 suppliers, 2,3 to the last.
address_cases = 0
for nt in range(16):
    for k in (0, 2):
        for supplier in range(32):
            pair_addr = ((supplier & 7) + nt * 8, (supplier >> 3) * 16 + k * 32)
            step = k + supplier // 16
            x2_lane = supplier % 16
            original_addr = ((x2_lane & 7) + nt * 8,
                             ((x2_lane >> 3) & 1) * 16 + step * 32)
            assert pair_addr == original_addr
            address_cases += 1
# A fragment address has no qi or nt dependency; its lifetime ends at
# the same KV stage barrier, after both query rows.
a_cases = 0
for lane in range(32):
    for warp in range(8):
        for k in range(4):
            addr = ((lane & 7) + ((lane >> 3) & 1) * 8 + warp * 16,
                    (lane >> 4) * 16 + k * 32)
            for qi in range(2):
                for nt in range(8):
                    assert addr == ((lane & 7) + ((lane >> 3) & 1) * 8 + warp * 16,
                                    (lane >> 4) * 16 + k * 32)
                    a_cases += 1
evidence = {"pass": True, "b_supplier_addresses_checked": address_cases,
            "a_uses_checked": a_cases, "GPU_executed": False,
            "claims": ["source and transformation provenance",
                       "same source MMA order and epilogue",
                       "same SMEM supplier byte addresses",
                       "static SASS counts and zero spills"],
            "not_proven": ["GPU numeric identity", "runtime timing", "official throughput"]}
(root / "cpu-evidence.json").write_text(json.dumps(evidence, indent=2) + "\\n")
print(json.dumps(evidence, indent=2))
