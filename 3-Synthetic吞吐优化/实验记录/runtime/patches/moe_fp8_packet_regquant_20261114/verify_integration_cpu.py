"""CPU-only integration tests. In-memory qualification fixtures are not GPU evidence."""
from pathlib import Path
from types import SimpleNamespace as NS
import ast,copy,hashlib,inspect,json,os,runpy,sys
ROOT=Path(__file__).resolve().parent
TASK3=ROOT.parents[2]
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
mode="packet384_control" if "--control" in sys.argv else "regquant"
for part in ("runtime/patches","runtime/patches/b12x_research",
             "runtime/patches/b12x_research/planner_research","runtime/patches/b12x_research/fusion_research",
             "runtime/patches/agrs_fp8_research"):
    sys.path.insert(0,str(TASK3/part))
from moe_fp8_packet_regquant_20261114 import integration as integ
from moe_fp8_packet_regquant_20261114 import qualification as qual
for p in (ROOT/"integration.py",ROOT/"qualification.py"):ast.parse(p.read_text())
qual.verify_integration_sources()
current=qual.verify_sources()
# These fixtures remain in memory; no successful GPU result is written.
layout={"status":"actual_QMMA_layout_and_epilogue_passed","checks":[
    {"case":case,"valid_rows":valid,"raw_QMMA_exact":True,"quant_bytes_exact":True,"tail_guard":True}
    for case in range(7) for valid in range(17)]}
report={"status":"single_GPU_packet_regquant_gate_passed","GPU":5,"source":current,
    "harness_sha256":hashlib.sha256((ROOT/"gpu_gate.py").read_bytes()).hexdigest(),
    "actual_MMA_layout_cases":119,"checks":[],"timings":[]}
for M,dt in sorted(qual.EXPECTED_MATRIX):
    for name in qual.EXPECTED_CASES:
        report["checks"].append({"M":M,"id_dtype":dt,"case":name,"finite":True,
            "relative_l2":0.0,"cosine":1.0,"scratch_guards":True,"output_guards":True})
    report["timings"].append({"M":M,"id_dtype":dt,"baseline_median_ms":1.0,
        "candidate_median_ms":.9,"relative_speedup":1/.9,"baseline_cv":.01,
        "candidate_cv":.01,"rounds":[{}, {}, {}]})
assert qual.validate_report(report,layout,current)["GPU_operator_qualified"]
negative=0
mutations=[
    lambda r,l:r.update(status="CPU_only"),
    lambda r,l:r.update(GPU=0),
    lambda r,l:r["source"].update(output_sha256={}),
    lambda r,l:r.update(harness_sha256="bad"),
    lambda r,l:r["checks"].pop(),
    lambda r,l:r["checks"][0].update(relative_l2=float("nan")),
    lambda r,l:r["checks"][0].update(output_guards=False),
    lambda r,l:r["timings"].pop(),
    lambda r,l:l["checks"].pop(),
    lambda r,l:l["checks"][0].update(raw_QMMA_exact=False),
    lambda r,l:r["timings"][0].update(rounds=[]),
]
for mutate in mutations:
    r,l=copy.deepcopy(report),copy.deepcopy(layout);mutate(r,l)
    try:qual.validate_report(r,l,current)
    except RuntimeError:negative+=1
    else:raise AssertionError("Invalid GPU evidence admitted")
os.environ.update(TASK3_MOE_PACKET_M384="1",TASK3_MOE_PACKET_REGQUANT="1",
    TASK3_PACKED_FP8_FUSED_ROWS="128,256,384,512",TASK3_PACKED_FP8_FUSED="1",
    TASK3_PACKET_GRAPH_OVERLAP="1",TASK3_PACKET_GRAPH_WHOLE_DECODE="1",
    TASK3_SM120_C4_FULLTILE_STREAMS="1",
    TASK3_MOE_PACKET_REGQUANT_GATE=str(TASK3/"results/does-not-exist-regquant-CPU-test/summary.json"))
try:integ._selection("regquant")
except RuntimeError as e:assert "GPU gate summary is missing" in str(e),str(e)
else:raise AssertionError("Unqualified model startup admitted")
calls=[]
def old(**kw):calls.append(("original",kw["binding"].a.shape[0]));return "original"
def new(**kw):calls.append(("candidate",kw["binding"].a.shape[0]));return "candidate"
router=integ.make_router(old,new)
def binding(M):return NS(a=NS(shape=(M,4096)),k=4096,n=2048,weight_E=64,num_topk=6,
    quant_mode="w4a8_mx",implementation="dynamic",execution_plan=NS(execution=NS(tile_m=16)))
for M in (128,256,384,512):
    assert router(binding=binding(M),task3_input_scales=None,task3_expert_map=None)==("candidate" if M in (384,512) else "original")
bad=binding(384);bad.n=1024
try:router(binding=bad,task3_input_scales=None,task3_expert_map=None)
except ValueError:pass
else:raise AssertionError("Bad shape entered candidate")
try:router(binding=binding(192),task3_input_scales=None,task3_expert_map=None)
except ValueError:pass
else:raise AssertionError("Unknown packet shape admitted")
# Real B12X/CUTE modules, real nightly source-pinned packet installer.
import flashinfer
assert str(Path(flashinfer.__file__).resolve()).startswith(str(TASK3/"runtime/venvs/vllm-nightly-be47189f3"))
from packed_fp8_transport_research.fused import packet_impl
from moe_fp8_packet_regquant_20261114.packet_impl import run_prequant as candidate
original=packet_impl.run_prequant
real_router=integ.make_router(original,candidate) if mode=="regquant" else original
try:
    with integ.capture_consumer(real_router,original):
        assert packet_impl.run_prequant is real_router
        raise LookupError("CPU restoration test")
except LookupError:pass
assert packet_impl.run_prequant is original
with integ.capture_consumer(real_router,original):
    sys.argv=["verify_real_worker_import_cpu.py","async"]
    runpy.run_path(str(TASK3/"runtime/patches/packed_fp8_transport_research/fused/verify_real_worker_import_cpu.py"),run_name="__main__")
assert packet_impl.run_prequant is original
from b12x_ep_adapter_v2 import _vllm_b12x
proof=integ.consumer_closure_proof(_vllm_b12x.B12xExperts,real_router)
assert proof["candidate_module"]==("moe_fp8_packet_regquant_20261114.packet_impl" if mode=="regquant" else None)
try:integ.consumer_closure_proof(_vllm_b12x.B12xExperts,original if mode=="regquant" else candidate)
except RuntimeError:pass
else:raise AssertionError("Old execute incorrectly accepted as candidate closure")
from packet_graph_overlap_research import integration as graph
from fulltile_streams_research import worker as fulltile
# Helper installs required packet/async sources and sets its own flags.
os.environ.update(TASK3_PACKET_GRAPH_OVERLAP="1",TASK3_PACKET_GRAPH_WHOLE_DECODE="1",
    TASK3_SM120_C4_FULLTILE_STREAMS="1")
config=NS(parallel_config=NS(enable_dbo=True,enable_expert_parallel=True,
    data_parallel_size=4,tensor_parallel_size=1,pipeline_parallel_size=1),
    model_config=NS(max_model_len=132099))
graph.install(config)
fulltile_state=fulltile.install_worker(NS(vllm_config=config))
assert fulltile_state["enabled"] and graph._STATE.rows==integ.PACKET_ROWS
assert issubclass(integ.Task3PacketFullTileRegquantWorkerExtension,
    integ.Task3PacketFullTileStreamsWorkerExtension)
integ._capacity_contract(config)
try:integ._capacity_contract(NS(model_config=NS(max_model_len=132096)))
except RuntimeError:pass
else:raise AssertionError("Headroom capacity was not enforced")
state=integ._finish(mode,{"GPU_operator_qualified":False,"CPU_test_fixture":True},
    real_router,original)
assert state["module_consumer_restored"] and state["candidate_global_rows"]==([384,512] if mode=="regquant" else [])
import torch
assert not torch.cuda.is_initialized()
result={"status":"CPU_real_integration_contract_passed","mode":mode,"negative_qualification_cases":negative,
    "missing_GPU_gate_blocks_startup":True,"shape_router_calls":calls,
    "exception_restores_original_module_binding":True,
    "real_packet_apply_and_warmup_closure":proof,"real_packet_graph_rows":sorted(graph._STATE.rows),
    "real_FullTileStreams_installer_enabled":fulltile_state["enabled"],
    "headroom_service_capacity":132099,"request_contract_unchanged":"131072 input + 1024 output",
    "actual_GPU_evidence_created":False,"GPU_initialized":False,"full_model_qualified":False}
(ROOT/("integration-control-cpu-evidence.json" if mode=="packet384_control" else "integration-cpu-evidence.json")).write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
