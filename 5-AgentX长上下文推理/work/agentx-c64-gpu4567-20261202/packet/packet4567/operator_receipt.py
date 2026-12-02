from hashlib import sha256
import json
from pathlib import Path
OPERATOR_GATE_MANIFEST='0c2e2c530583ad48772c4dec7065ccc1210b60b0de7646f9b76eb1aa9c832b82'
def require(ok,msg):
 if not ok:raise RuntimeError(msg)

def validate(path):
    """Consume the actual all-four-rank expanded eager+graph gate result."""
    RESULTS = Path("/home/zoujiarui/aiinfra/task4/results")
    path = Path(path).resolve()
    require(path.parent.parent == RESULTS and path.name == "summary.json", "Own packet operator receipt")
    value = json.loads(path.read_text())
    require(value.get("status") == "four_rank_two_private_lane_operator_gate_passed" and
        value.get("package_sha256") == OPERATOR_GATE_MANIFEST and
        value.get("physical_gpus") == [4,5,6,7], "Exact passed packet gate package/GPU identity")
    records = value.get("records_by_rank", [])
    require(len(records) == 4 and {r.get("rank") for r in records} == set(range(4)), "All four packet gate receipts")
    wanted = {((0,7,31,128), "torch.int32"), ((0,7,31,128), "torch.int64"),
              ((32,32,32,32), "torch.int32"), ((32,32,32,32), "torch.int64"),
              ((48,48,48,48), "torch.int32"), ((48,48,48,48), "torch.int64"),
              ((64,64,64,64), "torch.int32"), ((64,64,64,64), "torch.int64"),
              ((96,96,96,96), "torch.int32"), ((96,96,96,96), "torch.int64"),
              ((128,128,128,128), "torch.int32"), ((128,128,128,128), "torch.int64")}
    for rank in records:
        require(rank.get("passed") is True, "Packet operator rank did not pass")
        cases = rank.get("cases", [])
        require({(tuple(c["counts"]), c["id_dtype"]) for c in cases} == wanted and len(cases) == 12,
            "Original expanded count/dtype matrix required")
        for case in cases:
            require(len(case.get("checks", [])) == 6, "Three eager plus three live operator graph A/B/A checks")
            for pair in case["checks"]:
                require(len(pair) == 2, "Both independent lanes qualified")
                for lane in pair:
                    require(set(lane) == {"native", "packet", "fp8", "bf16"}, "All original consumer paths")
                    for stages in lane.values():
                        require(set(stages) == {"route", "partial", "bf16_rs"}, "Full route/partial/BF16 RS checks")
                        for metric in stages.values():
                            require(metric["finite"] and metric["relative_l2"] <= .03 and metric["cosine"] >= .999,
                                "Original numerical threshold violated")
        witnesses = rank.get("compile_witness", [])
        require({r["path"] for r in witnesses} == {"packet", "fp8", "bf16"} and
            all(r["deterministic_output"] and r["register_epilogue"] for r in witnesses),
            "Actual deterministic FC1 compilation witnesses")
    return dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest(),
        operator_package_sha256=OPERATOR_GATE_MANIFEST, all4_passed=True, full_model_qualified=False)

