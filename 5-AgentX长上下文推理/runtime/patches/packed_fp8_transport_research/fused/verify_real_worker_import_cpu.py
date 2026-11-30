"""Real nightly imports and default-off packet installation, without CUDA work."""
import os,sys,json,importlib.util
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[4]
for part in ("runtime/site-packages", "runtime/patches", "runtime/patches/b12x_research", "runtime/patches/b12x_research/planner_research", "runtime/patches/b12x_research/fusion_research", "runtime/patches/agrs_fp8_research"):
    sys.path.insert(0,str(ROOT/part))
assert os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU-only verification required"
mode=sys.argv[1] if len(sys.argv)>1 else "sync"
os.environ.update(TASK3_ENABLE_B12X_EP_RESEARCH="1", TASK3_B12X_EP_ADAPTER="v2", TASK3_B12X_EP_FUSED_MAP="1", TASK3_B12X_EP_WARMUP_GLOBAL="1", TASK3_AGRS_FP8_RESEARCH="1", TASK3_PACKED_FP8_FUSED="1", TASK3_AGRS_FP8_ASYNC_BRIDGE="0", TASK3_AGRS_ASYNC_NIGHTLY="0", TASK3_AGRS_GRAPH_OVERLAP="0")
import torch
from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as naive
cls=naive.MoEPrepareAndFinalizeNaiveDPEPModular
before=(cls.prepare_async,cls.finalize_async,cls._allocate_combine_input,cls.supports_async)
assert cls.supports_async(cls.__new__(cls)) is False
if mode=="async":
    os.environ["TASK3_AGRS_ASYNC_NIGHTLY"]="1"
    spec=importlib.util.spec_from_file_location("task3_agrs_async_nightly",ROOT/"runtime/patches/agrs_async_nightly/agrs_async_nightly.py")
    overlay=importlib.util.module_from_spec(spec);sys.modules[spec.name]=overlay;spec.loader.exec_module(overlay);overlay.install()
import b12x_ep_adapter_v2 as adapter
adapter.install()
import ownership_planner
ownership_planner.install_on_expert_class(adapter.Task3B12xEPExpertsV2,global_experts=256,strategy="ownership")
import task3_b12x_global_model_integration as integration
integration.install()
spec=importlib.util.spec_from_file_location("task3_agrs_fp8_entry",ROOT/"runtime/patches/agrs_fp8_research/entry.py")
entry=importlib.util.module_from_spec(spec);sys.modules[spec.name]=entry;spec.loader.exec_module(entry);entry.install()
if mode=="async":
    os.environ["TASK3_AGRS_FP8_ASYNC_BRIDGE"]="1"
    spec=importlib.util.spec_from_file_location("task3_agrs_fp8_async_bridge",ROOT/"runtime/patches/agrs_fp8_research/fp8_async_bridge.py")
    bridge=importlib.util.module_from_spec(spec);sys.modules[spec.name]=bridge;spec.loader.exec_module(bridge);bridge.install(overlay)
    before=(cls.prepare_async,cls.finalize_async,cls._allocate_combine_input,cls.supports_async)
from packed_fp8_transport_research.fused import worker_bootstrap as candidate
if mode=="async_missing":
    os.environ["TASK3_AGRS_FP8_ASYNC_BRIDGE"]="1"
    try: candidate.install(config=SimpleNamespace(parallel_config=SimpleNamespace(enable_dbo=False)))
    except RuntimeError as e:
        assert "Selected async path requires actual installed" in str(e),str(e)
        result={"mode":mode,"rejected":str(e)}
    else: raise AssertionError("Uninstalled async path was incorrectly accepted")
else:
    result=candidate.install(config=SimpleNamespace(parallel_config=SimpleNamespace(enable_dbo=False)))
    assert result["installed"] and result["configuration"]["transport_mode"]==("reviewed_async" if mode=="async" else "native_sync_noDBO")
    assert result["configuration"]["native_async_ABI_retained"] is (mode!="async")
    if mode=="async":
        assert before[0] is not cls.prepare_async
        assert before[1:]==(cls.finalize_async,cls._allocate_combine_input,cls.supports_async)
        assert cls.supports_async(cls.__new__(cls)) is True
    else:
        assert before==(cls.prepare_async,cls.finalize_async,cls._allocate_combine_input,cls.supports_async)
        assert cls.supports_async(cls.__new__(cls)) is False
    assert cls.prepare.__module__==candidate.__name__
    assert adapter._vllm_b12x.B12xExperts._task3_packet_fp8_fused
    assert issubclass(adapter._vllm_b12x.B12xExperts,entry._EXPERTS)
assert not torch.cuda.is_initialized(), "No CUDA initialization permitted"
result.update(mode=mode,cuda_initialized=torch.cuda.is_initialized(),uses_real_imports=True,native_supports_async=cls.supports_async(cls.__new__(cls)))
if os.environ.get("TASK3_CPU_EVIDENCE_PATH"):
    Path(os.environ["TASK3_CPU_EVIDENCE_PATH"]).write_text(json.dumps(result,indent=2,default=str))
print(json.dumps(result,indent=2,default=str))
