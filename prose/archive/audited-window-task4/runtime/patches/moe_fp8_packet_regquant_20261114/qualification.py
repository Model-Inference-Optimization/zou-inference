"""Strict read-only qualification check; imports no torch/CUDA."""
from __future__ import annotations
from pathlib import Path
import hashlib,json,math
from .entry import verify_sources
ROOT=Path(__file__).resolve().parent
TASK3=ROOT.parents[2]
EXPECTED_MATRIX={(384,"torch.int32"),(384,"torch.int64"),(512,"torch.int32"),(512,"torch.int64")}
EXPECTED_CASES={"random","zero_blocks","nonlocal_only","invalid_global","skew_one","local_balanced",
                "all_partial_counts","graph_live_packet_change_1","graph_live_packet_change_2"}
def _require(condition,message):
    if not condition:raise RuntimeError("Register-quant qualification: "+message)
def validate_report(report,layout,current):
    _require(report.get("status")=="single_GPU_packet_regquant_gate_passed","completed GPU gate required")
    _require(report.get("GPU") in (4,5,6,7),"gate used an unapproved device")
    for key in ("source_sha256","output_sha256","auxiliary_sha256"):
        _require(report.get("source",{}).get(key)==current.get(key),"gate source differs: "+key)
    _require(report.get("harness_sha256")==hashlib.sha256((ROOT/"gpu_gate.py").read_bytes()).hexdigest(),"harness drift")
    _require(report.get("actual_MMA_layout_cases")==119,"actual QMMA evidence incomplete")
    _require(layout.get("status")=="actual_QMMA_layout_and_epilogue_passed","actual QMMA probe failed")
    observed=set()
    for item in layout.get("checks",[]):
        key=(item.get("case"),item.get("valid_rows"))
        _require(key not in observed,"duplicate actual QMMA case")
        observed.add(key)
        _require(all(item.get(k) is True for k in ("raw_QMMA_exact","quant_bytes_exact","tail_guard")),"actual QMMA probe mismatch")
    _require(observed=={(case,valid) for case in range(7) for valid in range(17)},"actual QMMA case coverage differs")
    cases={}
    for item in report.get("checks",[]):
        key=(item.get("M"),item.get("id_dtype"))
        _require(key in EXPECTED_MATRIX,"unexpected operator shape")
        name=item.get("case")
        _require(name not in cases.setdefault(key,set()),"duplicate numeric case")
        cases[key].add(name)
        _require(all(item.get(k) is True for k in ("finite","scratch_guards","output_guards")),"finite or guard check failed")
        _require(isinstance(item.get("relative_l2"),(int,float)) and math.isfinite(item["relative_l2"]) and 0<=item["relative_l2"]<=.03,"relative L2 check failed")
        _require(isinstance(item.get("cosine"),(int,float)) and math.isfinite(item["cosine"]) and item["cosine"]>=.999,"cosine check failed")
    _require(set(cases)==EXPECTED_MATRIX and all(names==EXPECTED_CASES for names in cases.values()),"M384/M512 numeric coverage incomplete")
    timings={}
    for item in report.get("timings",[]):
        key=(item.get("M"),item.get("id_dtype"))
        _require(key in EXPECTED_MATRIX and key not in timings,"timing matrix differs")
        for field in ("baseline_median_ms","candidate_median_ms","relative_speedup","baseline_cv","candidate_cv"):
            _require(isinstance(item.get(field),(int,float)) and math.isfinite(item[field]) and item[field]>=0,"invalid timing: "+field)
        _require(item["baseline_median_ms"]>0 and item["candidate_median_ms"]>0,"zero timing")
        _require(abs(item["relative_speedup"]-item["baseline_median_ms"]/item["candidate_median_ms"])<1e-6,"speedup formula differs")
        _require(len(item.get("rounds",[]))>=3,"insufficient timing rounds")
        timings[key]={k:item[k] for k in ("relative_speedup","baseline_cv","candidate_cv")}
    _require(set(timings)==EXPECTED_MATRIX,"M384/M512 timing coverage incomplete")
    return {"GPU_operator_qualified":True,"actual_MMA_layout_qualified":True,
        "packet_global_rows":[128,256,384,512],"regquant_global_rows":[384,512],
        "timing":[dict(M=m,id_dtype=dt,**v) for (m,dt),v in sorted(timings.items())],
        "operator_faster_all_shapes":all(v["relative_speedup"]>1 for v in timings.values()),
        "four_rank_regquant_chain_qualified":False,"full_model_qualified":False,
        "qualification_scope":"synthetic single-GPU old-packet versus candidate; full-model run remains an experiment"}
def verify_integration_sources():
    manifest=json.loads((ROOT/"integration-manifest.json").read_text())
    for p,expected in manifest["source_sha256"].items():
        _require(hashlib.sha256(Path(p).read_bytes()).hexdigest()==expected,"integration dependency drift: "+p)
    for name,expected in manifest["generated_sha256"].items():
        _require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,"integration code drift: "+name)
    return manifest
def qualify(gate_path):
    current=verify_sources();verify_integration_sources()
    _require(bool(gate_path),"TASK3_MOE_PACKET_REGQUANT_GATE is required")
    path=Path(gate_path).expanduser().resolve()
    _require(path.is_relative_to(TASK3/"results"),"gate evidence must stay under task3/results")
    _require(path.is_file(),"GPU gate summary is missing: "+str(path))
    layout_path=path.with_name("actual-mma-layout.json")
    _require(layout_path.is_file(),"actual QMMA layout evidence is missing")
    report=json.loads(path.read_text());layout=json.loads(layout_path.read_text())
    result=validate_report(report,layout,current)
    result.update(gate_summary=str(path),gate_summary_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        actual_MMA_evidence_sha256=hashlib.sha256(layout_path.read_bytes()).hexdigest())
    return result
