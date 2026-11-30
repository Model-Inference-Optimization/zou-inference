"""No torch/CUDA imports or kernel compilation. Validate future GPU gate."""
import ast, importlib.util, json, os, subprocess, sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("next_gate",ROOT/"gate_gpu.py")
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
assert g.torch is None and "torch" not in sys.modules
ast.parse((ROOT/"gate_gpu.py").read_text())
cases=g.case_plan()
assert len(cases)==12
rows_checked=0
for c in cases:
    rows=g.logical_rows(c)
    assert len(rows)==c["rows"]
    assert len(set(x["owner"] for x in rows))==2
    assert sum(c["lengths"])==c["rows"]
    assert c["extra_width"]%64==0
    for i,row in enumerate(rows):
        rows_checked+=1
        assert row["owner"]==(0 if i<c["lengths"][0] else 1)
        assert len(row["main"])<=128
        assert len(row["extra"])<=c["extra_width"]
        assert len({x for x in row["extra"] if x>=0})==len([x for x in row["extra"] if x>=0])
        assert all(max(0,row["position"]-127)<=x<=row["position"] for x in row["main"])
        assert all(x<0 or x<(row["position"]+1)//c["ratio"] for x in row["extra"])
    assert rows[0]["main"]==[] and rows[0]["extra"]==[]
assert {c["mode"] for c in cases}=={"c4_fulltile","c128_masked"}
assert {c["extra_page"] for c in cases}=={2,64}
assert any(not c["sink"] for c in cases)
with patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":"0"},clear=False):
    with patch.object(g.subprocess,"run") as run:
        try:g.ensure_gpu_free()
        except RuntimeError:pass
        else:raise AssertionError("GPU0 accepted")
        run.assert_not_called()
for physical in ("4","5","6","7"):
    with patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":physical},clear=False):
        with patch.object(g.subprocess,"run",return_value=subprocess.CompletedProcess([],0,"1234\n","")):
            try:g.ensure_gpu_free()
            except RuntimeError:pass
            else:raise AssertionError("Occupied GPU accepted")
        with patch.object(g.subprocess,"run",return_value=subprocess.CompletedProcess([],0,"","")) as run:
            assert g.ensure_gpu_free()==physical
            assert run.call_args.args[0][2]==physical
for invalid in ("","4,5,6,7","GPU-uuid","7,0"):
    with patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":invalid},clear=False):
        try:g.ensure_gpu_free()
        except RuntimeError:pass
        else:raise AssertionError("Invalid physical selection accepted")
assert g.TASK4==Path("/home/zoujiarui/aiinfra/task4")
# Contract checked against installed binding, no import/compile.
up=Path(json.loads((ROOT/"manifest.json").read_text())["upstream"])
binding=(up/"data/csrc/sparse_mla_sm120/prefill_binding.cu").read_text()
assert "int64_t model_type, int64_t variant," in binding
assert "Optional<TensorView> extra_topk_length, bool extra_fp4)" in binding
model=(up/"data/include/flashinfer/attention/sparse_mla_sm120/model/model_type.h").read_text()
assert "MG_DUAL = 3" in model
gsource=(ROOT/"gate_gpu.py").read_text()
assert "sparse_mla_sm120_paged_attention" in gsource
assert ".install(" not in gsource
assert "case_plan(" in gsource and "torch" not in sys.modules
result={"status":"gate_CPU_contract_passed","cases":len(cases),"logical_rows_checked":rows_checked,
 "checks":["no_torch_import","syntax","two_histories","causal_logical_keys","unique_c4_keys",
 "C128_width_roundup","zero_rows","sink_and_no_sink","physical_GPU_scope",
 "busy_GPU_refusal","task4_output_scope","installed_typed_binding_contract"],
 "GPU_executed":False,"CUDA_compiled":False}
(ROOT/"gate-cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
