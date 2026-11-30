#!/usr/bin/env python3
"""Capture declared launch factors and source identity without importing vLLM."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_record(root, command, environment):
    def value(option, default=None):
        return command[command.index(option) + 1] if option in command else default

    spec = json.loads(value("--speculative-config", "{}"))
    graph = json.loads(value("--compilation-config", "{}"))
    offload = int(value("--kv-offloading-size", "0"))
    factors = {
        "moe": value("--moe-backend"),
        "spec_k": int(spec.get("num_speculative_tokens", 0)),
        "dbo": int("--enable-dbo" in command),
        "mbt": int(value("--max-num-batched-tokens")),
        "graph_cap": graph.get("max_cudagraph_capture_size"),
        "offload_gib": offload,
    }
    flag_names = (
        "TASK3_AGRS_FP8_RESEARCH", "TASK3_AGRS_FP8_ASYNC_BRIDGE", "TASK3_DYNAMIC_FP8", "TASK3_DYNAMIC_ONLINE_MODE", "TASK3_DYNAMIC_ONLINE_BACKEND_KEY", "TASK3_ENABLE_AGRS_ASYNC", "TASK3_NATIVE_ADAPTIVE", "TASK3_B12X_EP_WARMUP_GLOBAL", "TASK3_AGRS_ASYNC_NIGHTLY", "TASK3_AGRS_ALLOW_CUDA_GRAPH", "TASK3_B12X_EP_FUSED_MAP",
        "TASK3_DBO_RECURSIVE_MERGE", "TASK3_ALLOW_UNSUPPORTED_DBO_SPEC",
        "TASK3_ENABLE_B12X_EP_RESEARCH", "TASK3_B12X_EP_ADAPTER", "TASK3_B12X_EP_PLANNER", "TASK3_DBO_COMM_SMS",
        "TASK3_DSPARK_AUX_GUARD", "TASK3_SM120_VARLEN_INDEXER",
        "TASK3_ADAPTIVE_SM120", "TASK3_ADAPTIVE_DBO_BOUNDARIES",
        "TASK3_MHC_SINGLE_PASS", "TASK3_DBO_REPORT_ALL_ERRORS", "TASK3_SPARSE_ZERO_QUERY", "TASK3_SPARSE_ZERO_QUERY_NIGHTLY", "TASK3_DBO_ALIGN_INPUTS", "TASK3_AGRS_GRAPH_OVERLAP", "TASK3_DBO_PREFILL_PRELOAD", "TASK3_DBO_IMMEDIATE_EXCEPTIONS",
    )
    flags = {key: environment.get(key, "0") for key in flag_names}
    flags.update({key: value for key, value in environment.items() if key.startswith("TASK3_DYNAMIC_")})
    actual = {
        **factors,
        "draft_sample_method": spec.get("draft_sample_method", "none"),
        "spec_method": spec.get("method", "none"),
        "tp": int(value("--tensor-parallel-size")),
        "dp": int(value("--data-parallel-size")),
        "ep": int("--enable-expert-parallel" in command),
        "varlen": int(flags["TASK3_SM120_VARLEN_INDEXER"] == "1" or "sm120_varlen" in value("--worker-extension-cls", "")),
        "b12x_ep_adapter": flags["TASK3_B12X_EP_ADAPTER"] if flags["TASK3_ENABLE_B12X_EP_RESEARCH"] == "1" else "none",
        "b12x_ep_planner": flags["TASK3_B12X_EP_PLANNER"] if flags["TASK3_ENABLE_B12X_EP_RESEARCH"] == "1" else "none",
        "adaptive": int(bool(spec.get("enable_adaptive_verification", False))),
        "mhc_single_pass": int(flags["TASK3_MHC_SINGLE_PASS"]),
        "agrs_async": int(flags["TASK3_ENABLE_AGRS_ASYNC"] == "1" or flags["TASK3_AGRS_ASYNC_NIGHTLY"] == "1"),
        "agrs_nightly": int(flags["TASK3_AGRS_ASYNC_NIGHTLY"]),
        "agrs_fp8": int(flags["TASK3_AGRS_FP8_RESEARCH"]),
        "agrs_fp8_async_bridge": int(flags["TASK3_AGRS_FP8_ASYNC_BRIDGE"]),
        "dynamic_online_phase": flags["TASK3_DYNAMIC_ONLINE_MODE"],
        "b12x_fused_map": int(flags["TASK3_B12X_EP_FUSED_MAP"]),
        "agrs_graph": int(flags["TASK3_AGRS_ALLOW_CUDA_GRAPH"]),
        "agrs_graph_overlap": int(flags["TASK3_AGRS_GRAPH_OVERLAP"]),
        "dbo_comm_sms": int(flags["TASK3_DBO_COMM_SMS"]),
        "graph_mode": graph.get("cudagraph_mode", "DEFAULT"),
        "disable_eagle_block_drop": int(bool(spec.get("disable_eagle_block_drop", False))),
    }
    files = [root / "runtime/sitecustomize.py",
             root / "scripts/launch_vllm_dp4_ep4.sh",
             root / "scripts/capture_service_metadata.py"]
    files.extend(sorted((root / "runtime/patches").rglob("*.py")))
    source = {str(p.relative_to(root)): digest(p) for p in files if p.is_file()}
    runtime = Path(command[0]).parent.parent
    overlay_path = environment.get("TASK3_RUNTIME_SITE_PACKAGES", str(root / "runtime/site-packages"))
    site_packages = ([Path(overlay_path)] if overlay_path else []) + sorted(runtime.glob("lib/python*/site-packages"))
    distributions = {}
    for package in ("vllm", "torch", "flashinfer-python", "b12x"):
        matches = list(importlib.metadata.distributions(path=[str(p) for p in site_packages], name=package))
        distributions[package] = matches[0].version if matches else None
    vllm_root = next((p / "vllm" for p in site_packages if (p / "vllm").is_dir()), None)
    relevant = [
        "config/vllm.py", "config/speculative.py", "config/compilation.py",
        "v1/attention/backends/mla/indexer.py", "v1/attention/ops/metadata.py",
        "models/deepseek_v4/nvidia/flashinfer_sparse.py", "models/deepseek_v4/nvidia/model.py",
        "v1/worker/gpu/ubatch_utils.py", "v1/worker/ubatch_utils.py",
        "v1/worker/gpu/spec_decode/dspark/speculator.py",
        "v1/worker/gpu/spec_decode/adaptive_verification.py",
        "models/deepseek_v4/nvidia/dspark.py",
        "model_executor/kernels/mhc/tilelang_kernels.py",
        "model_executor/layers/fused_moe/modular_kernel.py",
        "third_party/deep_gemm/_C.py",
        "third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_paged_mqa_logits.cuh",
    ]
    installed = {name: digest(vllm_root / name) for name in relevant
                 if vllm_root is not None and (vllm_root / name).is_file()}
    model_path = Path(command[command.index("serve") + 1])
    model_hashes = {name: digest(model_path / name) for name in
                    ("config.json", "generation_config.json", "model.safetensors.index.json")
                    if (model_path / name).is_file()}
    return {
        "schema": 2, "factors": factors, "actual_factors": actual,
        "factor_semantics": "Declared command and overlay settings; resolved graph mode and kernel activation require service-log verification.",
        "overlay_flags": flags, "source_sha256": source,
        "installed_source_sha256": installed,
        "runtime_identity": {"vllm_bin": command[0], "python": str(runtime / "bin/python"),
                             "versions": distributions, "model": str(model_path),
                             "model_metadata_sha256": model_hashes,
                             "gpu_ids": [int(x) for x in environment["CUDA_VISIBLE_DEVICES"].split(",")],
            "site_packages_search_path": [str(p) for p in site_packages]},
        "additional_settings": {
            "max_seqs": int(value("--max-num-seqs")),
            "block_size": int(value("--block-size")),
            "gpu_memory_utilization": float(value("--gpu-memory-utilization")),
            "rejection_sample_method": spec.get("rejection_sample_method", "DEFAULT"),
            "adaptive_profile_context_len": environment.get("VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN"),
            "dbo_decode_threshold": value("--dbo-decode-token-threshold"),
            "dbo_prefill_threshold": value("--dbo-prefill-token-threshold"),
            "worker_extension_cls": value("--worker-extension-cls"),
            "worker_extension_dir": environment.get("TASK3_WORKER_EXTENSION_DIR"),
            "python_include_path": environment.get("CPATH"),
            "cuda_module_loading": environment.get("CUDA_MODULE_LOADING", "default"),
            "nccl_controls": {k: environment[k] for k in ("NCCL_PROTO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS") if k in environment},
            "deep_gemm_warmup": environment.get("VLLM_DEEP_GEMM_WARMUP", "default"),
        },
        "correctness_status": "unverified",
    }


if __name__ == "__main__":
    output, task_root, *command = sys.argv[1:]
    record = make_record(Path(task_root), command, os.environ)
    with Path(output).open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
