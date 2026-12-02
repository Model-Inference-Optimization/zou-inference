"""Read-only dependency verification and fresh process-local gate composition."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace

ROOT = Path(__file__).resolve().parent


def verify():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for relative, expected in manifest["files"].items():
        path = ROOT / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Gate package drift: " + relative)
    for absolute, expected in json.loads((ROOT / "native-pins.json").read_text()).items():
        if hashlib.sha256(Path(absolute).read_bytes()).hexdigest() != expected:
            raise RuntimeError("Installed dependency source drift: " + absolute)
    return hashlib.sha256((ROOT / "manifest.json").read_bytes()).hexdigest()


def compose():
    """Call in a new torchrun process, after distributed setup, before warmup."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "4,5,6,7":
        raise RuntimeError("Physical GPU 4,5,6,7 only")
    import torch
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe import _impl as native
    from vllm.model_executor.layers.fused_moe import b12x as vllm_b12x
    import b12x_ep_adapter_v2 as adapter
    import ownership_planner

    original = native.b12x_moe_fp4
    original_launch = native._launch_dynamic
    if original.__globals__ is not vars(native) or original_launch.__globals__ is not vars(native):
        raise RuntimeError("Native oracle function globals changed before composition")

    def cleared_native(**kwargs):
        if kwargs["deterministic_output"] is not True or kwargs["dynamic_route_mode"] != "grouped":
            raise RuntimeError("Oracle must use deterministic grouped output")
        kwargs["workspace"].route_output.zero_()
        return original_launch(**kwargs)

    # Native oracle retains native FC1/FC2 and a private native launch binding.
    # Later mapped dispatcher installation cannot redirect this oracle.
    oracle = FunctionType(original.__code__, dict(original.__globals__,
        _launch_dynamic=cleared_native), "native_deterministic_oracle", original.__defaults__)

    ownership_planner.install_on_expert_class(adapter.Task3B12xEPExpertsV2,
        global_experts=256, strategy="ownership")
    from reentry_packet import packet_dynamic, packet_impl, source_quant_packet
    from reentry_fp8 import task3_fp8_dynamic, task3_fp8_impl
    from reentry_fusion import task3_dynamic_mapped, task3_fusion_impl, fusion_entry
    from fc1det.phase1_register import W4A8MaterializedPhase1Kernel as Candidate

    modules = [("packet", packet_dynamic, packet_impl),
               ("fp8", task3_fp8_dynamic, task3_fp8_impl),
               ("bf16", task3_dynamic_mapped, task3_fusion_impl)]
    compile_witness = []
    for name, dynamic, impl in modules:
        if impl._DYNAMIC_KERNEL_CACHE:
            raise RuntimeError("Gate compile caches must start empty")
        dynamic.W4A8MaterializedPhase1Kernel = Candidate
        previous = impl.b12x_compile

        def checked_compile(func, *args, _name=name, _previous=previous, **kwargs):
            kernel = getattr(func, "_kernel", None)
            phase1 = getattr(kernel, "materialized_phase1_kernel", None)
            if kernel is not None:
                if not isinstance(phase1, Candidate):
                    raise RuntimeError("Actual consumer did not construct deterministic FC1 candidate: " + _name)
                if not phase1.deterministic_output or not phase1.task3_register_epilogue:
                    raise RuntimeError("Actual deterministic FC1 register epilogue is ineligible")
                compile_witness.append(dict(path=_name,
                    phase1_class=type(phase1).__module__ + "." + type(phase1).__name__,
                    deterministic_output=True, register_epilogue=True,
                    compile_spec=str(kwargs.get("compile_spec"))))
            return _previous(func, *args, **kwargs)

        impl.b12x_compile = checked_compile
    fusion_entry.verify_sources()
    experts_class = fusion_entry.fused_experts_class()
    if native.b12x_moe_fp4 is not original or oracle.__globals__["_launch_dynamic"] is not cleared_native:
        raise RuntimeError("Native oracle was redirected")
    witness = {
        "oracle_function": inspect.getsourcefile(original),
        "oracle_launch": inspect.getsourcefile(original_launch),
        "oracle_private_launch": True,
        "candidate_fc1_sha256": hashlib.sha256((ROOT / "fc1det/phase1_register.py").read_bytes()).hexdigest(),
        "mapped_dispatch": native._launch_dynamic.__module__ + "." + native._launch_dynamic.__qualname__,
        "custom_namespaces": ["task4_reentry_packet_det_v1", "task4_reentry_fp8_det_v1", "task4_reentry_bf16_det_v1"],
        "consumer_functions": {name: {"file": inspect.getsourcefile(impl._launch_dynamic),
             "fresh_global_launch": impl._launch_dynamic.__globals__ is vars(impl),
             "phase1_bound_exact": dynamic.W4A8MaterializedPhase1Kernel is Candidate}
             for name, dynamic, impl in modules},
    }
    return SimpleNamespace(torch=torch, fused=fused_moe, native=native, vllm_b12x=vllm_b12x,
        adapter=adapter, oracle=oracle, packet=packet_impl, fp8=task3_fp8_impl,
        fusion=fusion_entry, producer=source_quant_packet,
        experts_class=experts_class, witness=witness, compile_witness=compile_witness)
