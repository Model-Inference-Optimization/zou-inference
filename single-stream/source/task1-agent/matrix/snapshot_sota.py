#!/usr/bin/env python3
"""Read-only local service snapshot; no inference requests or engine imports.

Writes a new manifest and limits note. --verify-against performs the same
observations and compares configuration plus process identity without writing.
Only physical GPUs 4,5,6,7 are queried. Environment values use an explicit allowlist.
"""
from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs/reports/032-matrix-baseline-preflight"
ENV_ALLOWLIST = frozenset({
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_HOME", "CUDA_MODULE_LOADING",
    "PYTHONPATH", "VIRTUAL_ENV", "LD_LIBRARY_PATH", "CPATH", "C_INCLUDE_PATH",
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NCCL_ALGO", "NCCL_PROTO",
    "NCCL_P2P_DISABLE", "NCCL_P2P_LEVEL", "NCCL_SHM_DISABLE", "NCCL_IB_DISABLE",
    "NCCL_SOCKET_IFNAME", "NCCL_CUMEM_ENABLE", "NCCL_CUMEM_HOST_ENABLE",
    "VLLM_USE_V1", "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", "VLLM_USE_DEEP_GEMM",
    "VLLM_DISABLE_CUSTOM_ALL_REDUCE", "VLLM_USE_FLASHINFER_MOE_FP4",
    "VLLM_USE_FLASHINFER_MOE_FP8", "VLLM_USE_FLASHINFER_SAMPLER",
    "VLLM_ENABLE_V1_MULTIPROCESSING", "VLLM_ALL2ALL_BACKEND",
    "B12X_MHC_PDL", "B12X_W4A8_TINY_DECODE", "B12X_MHC_DECODE_SPLITS",
    "B12X_MHC_TILE_N", "B12X_MHC_BF16X2", "B12X_MHC_PARTIALS_PER_CTA",
    "B12X_MHC_FINALIZE", "B12X_TIMING",
})
SOURCE_FILES = (
    "b12x/moe/_shared/kernels/tiny_decode.py",
    "b12x/moe/fused_moe/_impl.py",
    "b12x/norm/mhc/_preparation.py",
    "b12x/norm/mhc/_tuning.py",
    "vllm/models/deepseek_v4/nvidia/dspark.py",
    "vllm/models/deepseek_v4/nvidia/model.py",
    "vllm/models/deepseek_v4/attention.py",
    "vllm/models/deepseek_v4/compressor.py",
    "vllm/models/deepseek_v4/quant_config.py",
    "vllm/v1/core/kv_cache_manager.py",
    "vllm/v1/core/kv_cache_coordinator.py",
    "vllm/v1/core/kv_cache_utils.py",
    "vllm/v1/core/single_type_kv_cache_manager.py",
    "vllm/config/cache.py",
    "vllm/config/scheduler.py",
    "vllm/engine/arg_utils.py",
    "torch/version.py",
)
MODEL_FILES = ("config.json", "generation_config.json", "tokenizer.json",
               "tokenizer_config.json", "chat_template.jinja")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    st = path.stat()
    return {"path": str(path), "sha256": h.hexdigest(), "size_bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns}


def get_http(base_url, endpoint):
    with urllib.request.urlopen(base_url.rstrip("/") + endpoint, timeout=10) as response:
        return response.status, response.read().decode()


def parse_cli(argv):
    result = {}
    pos = argv.index("serve") + 1
    if pos < len(argv) and not argv[pos].startswith("--"):
        result["model"] = argv[pos]
        pos += 1
    while pos < len(argv):
        value = argv[pos]
        if not value.startswith("--"):
            pos += 1
            continue
        key, sep, item = value[2:].partition("=")
        if sep:
            result[key] = item
        elif pos + 1 < len(argv) and not argv[pos + 1].startswith("--"):
            result[key] = argv[pos + 1]
            pos += 1
        else:
            result[key] = True
        pos += 1
    return result


def process_env(path):
    env = {}
    for field in (path / "environ").read_bytes().split(b"\0"):
        key, _, value = field.partition(b"=")
        name = key.decode(errors="replace")
        if name in ENV_ALLOWLIST:
            env[name] = value.decode(errors="replace")
    return env


def service_process(port):
    matches = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            # Check ownership before opening another process's arguments.
            if entry.stat().st_uid != os.getuid():
                continue
            argv = [v.decode() for v in (entry / "cmdline").read_bytes().split(b"\0") if v]
            if not any(Path(v).name == "vllm" for v in argv[:2]) or "serve" not in argv:
                continue
            cli = parse_cli(argv)
            if int(cli.get("port", 8000)) != port:
                continue
            if any(re.search(r"(?:api.?key|password|secret|access.?token)", key, re.I)
                   for key in cli):
                raise RuntimeError("Service has credential-bearing CLI flags; refusing to record arguments")
            env = process_env(entry)
            stat = (entry / "stat").read_text().rsplit(") ", 1)[1].split()
            ticks = int(stat[19])
            boot = next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                        if line.startswith("btime "))
            started = boot + ticks / os.sysconf("SC_CLK_TCK")
            matches.append({"pid": int(entry.name), "starttime_ticks": ticks,
                            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                            "started_at": dt.datetime.fromtimestamp(started, dt.timezone.utc).isoformat(),
                            "argv": argv, "env": env, "cli": cli,
                            "executable": str((entry / "exe").resolve()),
                            "cwd": str((entry / "cwd").resolve())})
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    if len(matches) != 1:
        raise RuntimeError(f"Expected one owned vLLM server on port {port}, found {len(matches)}")
    if matches[0]["env"].get("CUDA_VISIBLE_DEVICES") != "4,5,6,7":
        raise RuntimeError("Service CUDA_VISIBLE_DEVICES is not exactly 4,5,6,7")
    return matches[0]


def worker_processes(log, api_pid):
    result = []
    identities = sorted(set(re.findall(r"\((EngineCore|Worker_TP\d+) pid=(\d+)\)", log)))
    for role, pid_text in identities:
        path = Path("/proc") / pid_text
        if not path.exists() or path.stat().st_uid != os.getuid():
            continue
        stat = (path / "stat").read_text().rsplit(") ", 1)[1].split()
        result.append({"role": role, "pid": int(pid_text), "ppid": int(stat[1]),
                       "starttime_ticks": int(stat[19]), "env": process_env(path)})
    engine = [row for row in result if row["role"] == "EngineCore" and row["ppid"] == api_pid]
    if len(engine) != 1:
        raise RuntimeError("Cannot identify the live child EngineCore from startup log")
    workers = [row for row in result if row["role"].startswith("Worker_TP")
               and row["ppid"] == engine[0]["pid"]]
    if len(workers) != 4:
        raise RuntimeError("Expected four live TP workers belonging to this API process")
    for row in engine + workers:
        if row["env"].get("CUDA_VISIBLE_DEVICES") not in (None, "4,5,6,7"):
            raise RuntimeError("Engine/worker device mask differs from allowed GPU mask")
    return engine + workers


def parse_metrics(text):
    cache = []
    counters = {}
    for line in text.splitlines():
        if line.startswith("vllm:cache_config_info{"):
            labels = dict((key, json.loads('"' + value + '"')) for key, value in
                          re.findall(r'(\w+)="((?:\\.|[^"\\])*)"', line))
            cache.append(labels)
        if line.startswith("vllm:") and not line.startswith("vllm:cache_config_info"):
            name = line.split("{", 1)[0].split(" ", 1)[0]
            if name.endswith("_total") or name in {
                "vllm:num_requests_running", "vllm:num_requests_waiting",
                "vllm:kv_cache_usage_perc",
            }:
                try:
                    counters[name] = counters.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
    if len(cache) != 1:
        raise RuntimeError(f"Expected one cache_config_info metric, found {len(cache)}")
    return cache[0], counters


def gpu_snapshot():
    columns = ["index", "uuid", "name", "memory.total", "memory.used", "utilization.gpu",
               "power.draw", "temperature.gpu", "driver_version"]
    command = ["nvidia-smi", "--query-gpu=" + ",".join(columns),
               "--format=csv,noheader,nounits", "-i", "4,5,6,7"]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=15)
    rows = [dict(zip(columns, (cell.strip() for cell in row)))
            for row in csv.reader(io.StringIO(result.stdout))]
    if sorted(int(row["index"]) for row in rows) != [4, 5, 6, 7]:
        raise RuntimeError("GPU inventory differs from the four allowed GPUs")
    return rows


def gpu_process_snapshot():
    command = ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
               "--format=csv,noheader,nounits", "-i", "4,5,6,7"]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=15)
    return [{"gpu_uuid": row[0].strip(), "pid": int(row[1].strip()),
             "used_gpu_memory_mib": row[2].strip()}
            for row in csv.reader(io.StringIO(result.stdout)) if row]


def source_default_seqs(source, gpu, max_batched, cli):
    """Extract installed default without importing vLLM or executing GPU code."""
    if "max-num-seqs" in cli:
        return int(cli["max-num-seqs"]), "process argv --max-num-seqs"
    module = ast.parse(source)
    fn = next(node for node in ast.walk(module)
              if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "get_batch_defaults")
    condition = next(node for node in fn.body if isinstance(node, ast.If)
                     and "device_memory" in ast.unparse(node.test))
    memory_gib = float(gpu[0]["memory.total"]) / 1024
    name = gpu[0]["name"].lower()
    if memory_gib >= 160:
        branch = condition.body
    else:
        second = condition.orelse[0]
        if not isinstance(second, ast.If) or "70" not in ast.unparse(second.test):
            raise RuntimeError("Installed batch default structure changed")
        branch = second.body if memory_gib >= 70 and "a100" not in name else second.orelse
    assignment = next(node for node in branch if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "default_max_num_seqs"
                              for target in node.targets))
    values = {ast.unparse(key): ast.literal_eval(value)
              for key, value in zip(assignment.value.keys, assignment.value.values)}
    value = int(values["UsageContext.OPENAI_API_SERVER"])
    if cli.get("performance-mode") == "throughput":
        value *= 2
    return min(value, max_batched), "installed arg_utils.get_batch_defaults + owned GPU memory/name + API context; not runtime RPC"


def capture_manifest(base_url="http://127.0.0.1:8001", log_path=None):
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Only local HTTP service observation is supported")
    service = service_process(parsed.port or 80)
    cli = service["cli"]
    health_status, _ = get_http(base_url, "/health")
    _, model_body = get_http(base_url, "/v1/models")
    _, metrics_text = get_http(base_url, "/metrics")
    models = json.loads(model_body)["data"]
    model = next(model for model in models if model["id"] == cli.get("served-model-name"))
    model_path = Path(cli["model"]).resolve()
    if model_path != Path(model["root"]).resolve():
        raise RuntimeError("/v1/models root differs from process argv")
    cache, counters = parse_metrics(metrics_text)
    gpu = gpu_snapshot()
    gpu_processes = gpu_process_snapshot()
    venv = Path(service["env"].get("VIRTUAL_ENV", Path(service["argv"][0]).parent.parent))
    sites = list((venv / "lib").glob("python*/site-packages"))
    if len(sites) != 1:
        raise RuntimeError("Cannot identify unique service site-packages")
    site = sites[0]
    log_path = Path(log_path or ROOT / "outputs/vllm-serve.log").resolve()
    with log_path.open("rb") as stream:
        log = stream.read(4 * 1024 * 1024).decode(errors="replace")
    if f"APIServer pid={service['pid']}" not in log:
        raise RuntimeError("Startup log does not match the running API PID")
    lines = log.splitlines()
    service["children"] = worker_processes(log, service["pid"])
    group_match = re.search(r"kv cache group sizes (\([^\n]+\))", log)
    lcm_match = re.search(r"kv lcm block sizes (\d+)", log)
    if not group_match or not lcm_match:
        raise RuntimeError("Actual KV group alignment is absent from startup log")
    groups = list(ast.literal_eval(group_match.group(1)))
    alignment = int(lcm_match.group(1))
    if math.lcm(*groups) != alignment:
        raise RuntimeError("Logged KV group sizes do not match logged scheduler LCM")
    batched_match = re.search(r"max_num_batched_tokens=(\d+)", log)
    if not batched_match:
        raise RuntimeError("Resolved max_num_batched_tokens is absent from startup log")
    max_batched = int(batched_match.group(1))
    args_source = (site / "vllm/engine/arg_utils.py").read_text()
    max_seqs, seq_source = source_default_seqs(args_source, gpu, max_batched, cli)
    framework_files = {}
    for rel in SOURCE_FILES:
        path = site / rel
        if path.is_file():
            framework_files[rel] = sha256_file(path)
    patch_path = Path(service["env"].get("PYTHONPATH", "")) / "sitecustomize.py"
    if patch_path.is_file():
        framework_files["active_sitecustomize"] = sha256_file(patch_path)
    model_files = {name: sha256_file(model_path / name) for name in MODEL_FILES
                   if (model_path / name).is_file()}
    versions = {}
    wanted = {"vllm", "torch", "b12x", "triton", "flashinfer-python", "deep-gemm",
              "transformers", "tokenizers"}
    for distribution in importlib.metadata.distributions(path=[str(site)]):
        name = distribution.metadata.get("Name", "").lower().replace("_", "-")
        if name in wanted:
            versions[name] = distribution.version
    torch_version = ast.parse((site / "torch/version.py").read_text())
    for node in torch_version.body:
        name = None
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        if name in {"__version__", "cuda", "git_version"}:
            versions["torch_" + name.strip("_")] = ast.literal_eval(node.value)
    compilation = json.loads(cli.get("compilation-config", "{}"))
    speculative = json.loads(cli.get("speculative-config", "{}"))
    actual = {
        "served_model_name": model["id"], "model_path": str(model_path),
        "max_model_len": int(model["max_model_len"]),
        "tensor_parallel_size": int(cli.get("tensor-parallel-size", 1)),
        "expert_parallel": bool(cli.get("enable-expert-parallel", False)),
        "moe_backend": cli.get("moe-backend", "auto"),
        "kv_cache_dtype": cache["cache_dtype"],
        "indexer_kv_dtype": cli.get("attention_config.indexer_kv_dtype"),
        "flashinfer_autotune_disabled": bool(cli.get("no-enable-flashinfer-autotune")),
        "gpu_memory_utilization": float(cache["gpu_memory_utilization"]),
        "speculative_config": speculative, "compilation_config": compilation,
        "max_num_batched_tokens": max_batched,
        "max_num_seqs": max_seqs, "max_num_seqs_provenance": seq_source,
        "enable_prefix_caching": cache.get("enable_prefix_caching") == "True",
        "kv_cache_size_tokens": int(cache["kv_cache_size_tokens"]),
        "num_gpu_blocks": int(cache["num_gpu_blocks"]),
        "cache_config_block_size": int(cache["block_size"]),
        "effective_attention_block_size": int(cache["effective_attention_block_size"]),
        "kv_group_block_sizes": groups, "scheduler_block_size": alignment,
        "cache_hit_alignment_tokens": alignment,
        "cache_hit_alignment_provenance": "startup group LCM; source requires aligned Mamba to permit sub-block hits; model has no Mamba",
    }
    tiny = (site / "b12x/moe/_shared/kernels/tiny_decode.py").read_text()
    impl = (site / "b12x/moe/fused_moe/_impl.py").read_text()
    checks = {
        "health_200": health_status == 200,
        "gpu_mask_4_5_6_7": service["env"].get("CUDA_VISIBLE_DEVICES") == "4,5,6,7",
        "pdl_enabled": service["env"].get("B12X_MHC_PDL") == "1",
        "worker_pdl_no_observed_conflict": all(row["env"].get("B12X_MHC_PDL") in (None, "1")
                                               for row in service["children"]),
        "worker_pythonpath_no_observed_conflict": all(row["env"].get("PYTHONPATH") in
                                                    (None, service["env"].get("PYTHONPATH"))
                                                    for row in service["children"]),
        "four_workers_present_on_allowed_gpus": {
            row["pid"] for row in service["children"] if row["role"].startswith("Worker_TP")
        }.issubset({row["pid"] for row in gpu_processes}),
        "n128pad_pythonpath": patch_path.resolve() == (ROOT / "patch_n128/sitecustomize.py").resolve(),
        "n128pad_loaded_log": "[n128pad] wrapped weights_proj out=64 pad=128" in log,
        "tiny_decode_m8_kernel": "m > 8" in tiny,
        "tiny_decode_m8_route": "1 <= num_tokens <= 8" in impl,
        "tiny_decode_not_disabled": service["env"].get("B12X_W4A8_TINY_DECODE", "1") != "0",
        "tp4_no_ep": actual["tensor_parallel_size"] == 4 and not actual["expert_parallel"],
        "b12x_backend": actual["moe_backend"] == "b12x",
        "dspark_k5": speculative.get("method") == "dspark" and speculative.get("num_speculative_tokens") == 5,
        "cudagraph_1536": compilation.get("max_cudagraph_capture_size") == 1536,
        "model_limit_agrees": actual["max_model_len"] == int(cli["max-model-len"]),
    }
    if not all(checks.values()):
        raise RuntimeError("SOTA validation failed: " + ", ".join(k for k, v in checks.items() if not v))
    model_hashes = {k: v["sha256"] for k, v in model_files.items()}
    framework_hashes = {k: v["sha256"] for k, v in framework_files.items()}
    launch = {"argv": service["argv"], "environment": service["env"], "actual_config": actual,
              "cache_config": cache,
              "child_environment": [{"role": child["role"], "environment": child["env"]}
                                    for child in service["children"]]}
    hardware = [{key: row[key] for key in ("index", "uuid", "name", "memory.total", "driver_version")}
                for row in gpu]
    fingerprint = {
        "model_revision": digest(model_hashes),
        "framework_revision": digest({"versions": versions, "source_files": framework_hashes}),
        "launch_config": digest(launch),
    }
    fingerprint["config_fingerprint"] = digest({**fingerprint, "hardware": hardware})
    evidence_patterns = ("Initializing a V1 LLM engine", "Available KV cache memory:",
                         "GPU KV cache size:", "kv cache group sizes", "kv lcm block sizes",
                         "Chunked prefill is enabled", "[n128pad] wrapped weights_proj")
    evidence = [{"line": idx + 1, "text": line} for idx, line in enumerate(lines)
                if any(pattern in line for pattern in evidence_patterns)]
    # Keep one representative patch confirmation instead of dozens of layers/ranks.
    patch_evidence = next((line for line in evidence if "[n128pad]" in line["text"]), None)
    evidence = [line for line in evidence if "[n128pad]" not in line["text"]]
    if patch_evidence:
        evidence.append(patch_evidence)
    # Reject a concurrent restart instead of combining two different service instances.
    current_process = service_process(parsed.port or 80)
    if any(current_process[key] != service[key] for key in ("pid", "starttime_ticks", "boot_id")):
        raise RuntimeError("Service restarted during snapshot")
    return {
        "schema_version": 1, "captured_at": utcnow(), "base_url": base_url,
        "service": service, "actual_config": actual, "cache_config_metric": cache,
        "metrics": counters, "gpu_snapshot": gpu, "gpu_processes": gpu_processes, "versions": versions,
        "files": {"model": model_files, "framework": framework_files},
        "fingerprint": fingerprint, "config_fingerprint": fingerprint["config_fingerprint"],
        "sota_validation": checks,
        "startup_log": {"path": str(log_path), "observed_prefix_bytes": len(log.encode()), "evidence": evidence},
        "limits": {
            "max_model_len": actual["max_model_len"],
            "max_num_seqs": max_seqs, "max_num_seqs_provenance": seq_source,
            "max_num_batched_tokens": max_batched,
            "kv_cache_size_tokens": actual["kv_cache_size_tokens"],
            "cache_hit_alignment_tokens": alignment,
            "warm_input_min_tokens_for_nonzero_hit": alignment + 1,
            "warm_isl_256_possible": 256 > alignment,
            "warm_hit_upper_bound_formula": "floor((input_tokens - 1) / alignment) * alignment / input_tokens",
            "kv_concurrency_is_exclusion_rule": False,
            "kv_concurrency_note": "KV-token capacity is a workload-dependent residency estimate; sharing, compressed/SWA groups and queuing prevent treating capacity/sequence_length as a strict request-concurrency limit.",
        },
        "limitations": [
            "Hashes identify installed files on disk, not a byte-for-byte introspection of Python objects already loaded into the live engine.",
            "Worker /proc/environ omits CUDA_VISIBLE_DEVICES, PDL and PYTHONPATH in this process setup; missing fields are unknown, not false. Parent launch environment, patch-load logs and worker presence on GPUs 4-7 provide complementary evidence.",
            "max_num_seqs is inferred from the installed source default and device facts because the server exposes no scheduler config RPC.",
            "No model weight shards were read or hashed; model_revision fingerprints small configuration/tokenizer files only.",
            "No generation, tokenization, cache reset, profiling, restart or GPU compute was performed.",
        ],
    }


def verify_manifest(current, expected):
    differences = []
    if current["config_fingerprint"] != expected["config_fingerprint"]:
        differences.append("config_fingerprint")
    for field in ("pid", "starttime_ticks", "boot_id"):
        if current["service"][field] != expected["service"][field]:
            differences.append("service." + field)
    children = lambda manifest: [(child["role"], child["pid"], child["starttime_ticks"])
                                  for child in manifest["service"]["children"]]
    if children(current) != children(expected):
        differences.append("service.children")
    return differences


def limits_markdown(manifest):
    config = manifest["actual_config"]
    limits = manifest["limits"]
    return f"""# Matrix SOTA 只读预检

采集时间：{manifest['captured_at']}。服务 PID={manifest['service']['pid']}，启动于 {manifest['service']['started_at']}。
配置指纹：`{manifest['config_fingerprint']}`。

实际服务为 n128pad + mHC PDL + tiny_decode M≤8 + b12x + DSpark K=5 + TP4，GPU 仅 4–7。
检查依据为当前进程 argv/白名单环境、当前 API、启动日志、安装源码；未运行生成请求。

| 参数 | 实际值 | 依据 |
|---|---:|---|
| max_model_len | {config['max_model_len']} | /v1/models 与 argv 交叉确认 |
| max_num_batched_tokens | {config['max_num_batched_tokens']} | 当前 PID 的启动日志 |
| max_num_seqs | {config['max_num_seqs']} | 安装源码默认 + 96 GiB GPU + API server；非运行时 RPC |
| KV 容量（token） | {config['kv_cache_size_tokens']} | /metrics cache_config_info |
| GPU cache blocks | {config['num_gpu_blocks']} | /metrics；混合缓存不能简单乘一个 block_size 得到 token 容量 |
| cache_config.block_size | {config['cache_config_block_size']} | /metrics |
| effective_attention_block_size | {config['effective_attention_block_size']} | /metrics |
| 分组块大小 | {config['kv_group_block_sizes']} | 启动日志 |
| scheduler/cache-hit 对齐 | {config['scheduler_block_size']} | 分组 LCM 与源码 |
| prefix caching | {config['enable_prefix_caching']} | /metrics 与启动日志 |

## 为什么 169 / 256 token 的 prompt 无命中

`vllm/v1/core/kv_cache_manager.py:get_computed_blocks` 将最大命中长度限制为输入长度−1，
因为最后一个 token 必须重算 logits。`kv_cache_coordinator.py:_cache_hit_alignment_tokens`
在无 aligned Mamba 的本模型上使用 scheduler block size={config['scheduler_block_size']}。
因此上界为 `floor((ISL−1)/{config['scheduler_block_size']})×{config['scheduler_block_size']}`，
169 或精确总 ISL=256 都只能命中 0 token。启动时缓存启用；030 报告将零命中解释为默认关闭是错误的。
这里 ISL 必须是请求实际完整输入 token 数（包括聊天模板），不能用正文长度替代。

warm256 在当前服务上无法满足非零命中或 ≥50% 命中要求，可记录为 `warm_cache_unrealizable`，
保留矩阵点及排除理由。不能悄悄加长输入令它变成另一个 ISL。至少 {limits['warm_input_min_tokens_for_nonzero_hit']}
token 才可能命中第一块；这只是必要条件，实际还需预热、匹配前缀及存活缓存块。

## 合法性边界

- `ISL + OSL > {config['max_model_len']}` 是当前服务长度不合法；矩阵最大 131072+8192=139264 仍合法。
- `C > max_num_seqs` 表示无法同时在引擎执行，不等同客户端并发请求非法；排队策略需要独立记录。
- KV 容量 / 请求总长只能作粗驻留估计，不能据此排除高并发；warm共享、压缩/SWA及调度都会改变占用。
- raw metrics、source/config/tokenizer SHA256 和白名单环境见 manifest.json。未读取156 GB权重分片。

重新核验：`python3 matrix/snapshot_sota.py --verify-against {DEFAULT_OUTPUT / 'manifest.json'}`。
核验只读不覆盖快照；比较配置指纹及 PID/启动ticks/boot_id，漂移返回非零退出码。
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--log-path", type=Path, default=ROOT / "outputs/vllm-serve.log")
    parser.add_argument("--verify-against", type=Path)
    args = parser.parse_args(argv)
    manifest = capture_manifest(args.base_url, args.log_path)
    if args.verify_against:
        expected = json.loads(args.verify_against.read_text())
        differences = verify_manifest(manifest, expected)
        print(json.dumps({"ok": not differences, "differences": differences,
                          "config_fingerprint": manifest["config_fingerprint"],
                          "pid": manifest["service"]["pid"], "captured_at": manifest["captured_at"]}))
        return 2 if differences else 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    with manifest_path.open("x") as output:
        output.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    with (args.output_dir / "limits.md").open("x") as output:
        output.write(limits_markdown(manifest))
    print(json.dumps({"manifest": str(manifest_path), "config_fingerprint": manifest["config_fingerprint"],
                      "pid": manifest["service"]["pid"], "limits": manifest["limits"]}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, StopIteration, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"snapshot failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
