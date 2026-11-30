#!/usr/bin/env python3
"""完整笛卡尔积服务基准。默认只生成计划；只有 --run 才发请求。

依赖同目录 matrix_client.py、matrix_monitor.py；仅实际运行时需要 transformers。
配置使用 JSON。配置、输入语料、程序版本和服务指纹共同决定续跑身份。
不修改服务配置、不清全局缓存、不重启服务。无法证实轮间隔离时停止发压。
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import tempfile
import threading
import time
import uuid

VERSION = "3.1"
AXES = ("isl_tokens", "osl_tokens", "content", "concurrency", "cache_state", "arrival")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def default_config():
    root = str(Path.home() / "aiinfra/task1-agent/outputs/bench/workloads")
    return {
        "schema_version": 1,
        "server": {
            "url": "http://127.0.0.1:8001", "model": "deepseek-v4-flash",
            "tokenizer_path": str(Path.home() / "aiinfra/models/DeepSeek-V4-Flash-0731"),
            "max_model_len": None, "cache_salt_supported": None,
            "fingerprint": {"model_revision": None, "framework_revision": None,
                            "launch_config": None},
        },
        "axes": {
            "isl_tokens": [256, 2048, 8192, 32768, 131072],
            "osl_tokens": [128, 512, 2048, 8192],
            "content": ["code", "math", "chat"],
            "concurrency": [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 700],
            "cache_state": ["cold", "warm"],
            "arrival": [{"mode": "closed-loop", "rate": None}] + [
                {"mode": mode, "rate": rate}
                for mode in ("fixed", "poisson") for rate in (1, 4, 16)],
        },
        "generation": {"temperature": 0.0, "top_p": 1.0},
        "generation_axes": {},
        "corpora": {name: {"path": root + "/" + name + "/isl{isl}.jsonl"}
                    for name in ("code", "math", "chat")},
        "measurement": {
            "duration_s": 60, "warmup_duration_s": 10, "warmup_rounds": 1,
            "repeats": 3, "max_requests": 10000, "timeout_s": 180,
            "window_s": 10, "min_requests": 30, "continuous_usage": True,
            "isl_tolerance_tokens": 0, "seed": 20261103,
        },
        "isolation": {
            "quiet_s": 5, "idle_timeout_s": 300, "poll_s": 1,
            "cooldown_s": 10, "max_start_temp_c": None,
            "gpu_ids": [4, 5, 6, 7], "gpu_interval_s": 1,
            "metrics_interval_s": 1, "min_warm_hit_ratio": 0.5,
        },
        "execution": {"order": "shuffle", "seed": 20261103},
    }


def positive(value, name, integer=False, zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(name + " 必须是有限数值")
    if (integer and not isinstance(value, int)) or value < 0 or (not zero and value == 0):
        raise ValueError(name + " 取值非法")


def validate_config(config):
    if config.get("schema_version") != 1:
        raise ValueError("schema_version 必须为 1")
    axes = config["axes"]
    if set(axes) != set(AXES):
        raise ValueError("axes 必须且只能包含 " + ", ".join(AXES))
    for name, values in list(axes.items()) + list(config.get("generation_axes", {}).items()):
        if not isinstance(values, list) or not values:
            raise ValueError(name + " 必须是非空档位列表")
        if len({canonical(v) for v in values}) != len(values):
            raise ValueError(name + " 含重复档位")
    for name in ("isl_tokens", "osl_tokens", "concurrency"):
        for value in axes[name]:
            positive(value, name, integer=True)
    for name in axes["content"]:
        if not isinstance(name, str) or not name:
            raise ValueError("content 必须为非空字符串")
    if not set(axes["cache_state"]) <= {"cold", "warm"}:
        raise ValueError("cache_state 仅支持 cold/warm")
    for arrival in axes["arrival"]:
        if not isinstance(arrival, dict) or set(arrival) != {"mode", "rate"}:
            raise ValueError("arrival 每档必须包含 mode 和 rate")
        if arrival["mode"] not in ("closed-loop", "sequential", "fixed", "poisson"):
            raise ValueError("未知到达模式")
        if arrival["mode"] in ("fixed", "poisson"):
            positive(arrival["rate"], "arrival.rate")
        elif arrival["rate"] is not None:
            raise ValueError("闭环/sequential 的 rate 必须为 null；避免重复计算同一负载")
    generation = config.get("generation", {})
    gen_axes = config.get("generation_axes", {})
    if set(gen_axes) & set(AXES):
        raise ValueError("generation_axes 不能与负载轴重名")
    if set(generation) & set(gen_axes):
        raise ValueError("generation 与 generation_axes 不得重名")
    reserved = {"model", "messages", "max_tokens", "max_completion_tokens", "stream",
                "stream_options", "cache_salt", "n"}
    if reserved & (set(generation) | set(gen_axes)):
        raise ValueError("generation 不能覆盖矩阵/计量保留字段")
    server = config["server"]
    from urllib.parse import urlsplit
    parsed = urlsplit(server["url"])
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("server.url 必须为 HTTP(S) 服务地址")
    if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/"):
        raise ValueError("server.url 使用无凭据的服务根地址，不附 /v1")
    if not server.get("model"):
        raise ValueError("缺少 model")
    if server.get("max_model_len") is not None:
        positive(server["max_model_len"], "max_model_len", integer=True)
    m = config["measurement"]
    for key in ("duration_s", "warmup_duration_s", "timeout_s", "window_s"):
        positive(m[key], key)
    for key in ("repeats", "max_requests", "min_requests"):
        positive(m[key], key, integer=True)
    for key in ("warmup_rounds", "isl_tolerance_tokens"):
        positive(m[key], key, integer=True, zero=True)
    if m.get("min_duration_s") is not None:
        positive(m["min_duration_s"], "min_duration_s")
        if m["min_duration_s"] > m["duration_s"]:
            raise ValueError("min_duration_s cannot exceed duration_s (hard admission limit)")
    if m.get("check_interval_s") is not None:
        positive(m["check_interval_s"], "check_interval_s")
    if m.get("target_requests") is not None:
        positive(m["target_requests"], "target_requests", integer=True)
        if m.get("min_duration_s") is not None:
            raise ValueError("fixed request anchor and adaptive duration are separate policies")
        if m["target_requests"] > m["max_requests"]:
            raise ValueError("target_requests exceeds max_requests")
        if any(a["mode"] not in ("closed-loop", "sequential") for a in axes["arrival"]):
            raise ValueError("target_requests requires closed-loop or sequential arrival")
    isolation = config["isolation"]
    for key in ("quiet_s", "idle_timeout_s", "poll_s", "gpu_interval_s", "metrics_interval_s"):
        positive(isolation[key], key)
    positive(isolation["cooldown_s"], "cooldown_s", zero=True)
    if not 0 <= isolation["min_warm_hit_ratio"] <= 1:
        raise ValueError("min_warm_hit_ratio 应在 [0,1]")
    if isolation["idle_timeout_s"] < isolation["quiet_s"]:
        raise ValueError("idle_timeout_s 必须至少覆盖 quiet_s")
    if isolation.get("max_start_temp_c") is not None:
        positive(isolation["max_start_temp_c"], "max_start_temp_c")
    if config["execution"]["order"] not in ("shuffle", "lexical"):
        raise ValueError("execution.order 仅支持 shuffle/lexical")
    canonical(config)


def iter_cases(config):
    validate_config(config)
    ga = config.get("generation_axes", {})
    names = list(AXES) + sorted(ga)
    levels = [config["axes"][k] if k in AXES else ga[k] for k in names]
    for values in itertools.product(*levels):
        raw = dict(zip(names, values))
        condition = {k: raw[k] for k in AXES}
        condition["generation"] = {**config.get("generation", {}), **{k: raw[k] for k in ga}}
        reasons = []
        limit = config["server"].get("max_model_len")
        if limit is not None and condition["isl_tokens"] + condition["osl_tokens"] > limit:
            reasons.append("isl_plus_osl_exceeds_max_model_len")
        if condition["arrival"]["mode"] == "sequential" and condition["concurrency"] != 1:
            reasons.append("sequential_requires_concurrency_one")
        alignment = config["server"].get("cache_alignment_tokens")
        if alignment and condition["cache_state"] == "warm" and config["measurement"]["isl_tolerance_tokens"] == 0:
            # A known server constraint, not a memory-capacity heuristic.
            # The last prompt token must be recomputed; cache hits align down.
            max_isl = condition["isl_tokens"] + config["measurement"]["isl_tolerance_tokens"]
            upper_hit_ratio = ((max_isl - 1) // alignment * alignment) / max_isl
            if upper_hit_ratio < config["isolation"]["min_warm_hit_ratio"]:
                reasons.append("warm_hit_threshold_exceeds_block_aligned_maximum")
        yield {"id": digest(condition)[:24], "condition": condition,
               "status": "excluded" if reasons else "pending", "reason": reasons}


def plan_counts(config):
    total = excluded = 0
    for case in iter_cases(config):
        total += 1
        excluded += case["status"] == "excluded"
    planned = total - excluded
    m = config["measurement"]
    return {"theoretical": total, "excluded": excluded, "planned": planned,
            "formal_rounds": planned * m["repeats"],
            "warmup_rounds": planned * m["warmup_rounds"]}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        if path.name.endswith(".gz"):
            with tmp.open("xb") as raw:
                with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=3) as compressed:
                    import io
                    with io.TextIOWrapper(compressed, encoding="utf-8") as f:
                        json.dump(value, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                raw.flush()
                os.fsync(raw.fileno())
        else:
            with tmp.open("x", encoding="utf-8") as f:
                json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_plan(config, outdir):
    validate_config(config)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    frozen = out / "config.json"
    if frozen.exists() and json.loads(frozen.read_text()) != config:
        raise ValueError("输出目录已有不同配置；使用新的输出目录，不能混合结果")
    counts = plan_counts(config)
    m = config["measurement"]
    summary = {**counts, "config_hash": digest(config), "version": VERSION,
               "formal_admission_hours": counts["formal_rounds"] * m["duration_s"] / 3600,
               "context_feasibility": "declared_limit" if config["server"].get("max_model_len") else "unknown",
               "note": "时长只计正式发起窗口；另有预热、隔离、预填充和排空。未测不等于完成。"}
    if not (out / "plan.jsonl").exists():
        tmp = out / "plan.jsonl.tmp"
        with tmp.open("w", encoding="utf-8") as f:
            for case in iter_cases(config):
                case["formal_rounds"] = m["repeats"]
                case["warmup_rounds"] = m["warmup_rounds"]
                f.write(canonical(case) + "\n")
        os.replace(tmp, out / "plan.jsonl")
    atomic_json(frozen, config)
    atomic_json(out / "plan_summary.json", summary)
    return summary


def corpus_path(config, content, isl):
    spec = config["corpora"].get(content)
    if not isinstance(spec, dict) or not spec.get("path"):
        raise ValueError("未配置语料：" + content)
    return Path(os.path.expanduser(spec["path"].format(isl=isl, content=content))).resolve()


def corpus_inventory(config):
    inventory = {}
    for content, isl in itertools.product(config["axes"]["content"], config["axes"]["isl_tokens"]):
        key = content + ":" + str(isl)
        path = None
        try:
            path = corpus_path(config, content, isl)
            inventory[key] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        except (OSError, ValueError, KeyError) as exc:
            inventory[key] = {"path": str(path or ""), "sha256": None, "error": str(exc)}
    return inventory


def code_hashes():
    base = Path(__file__).resolve().parent
    return {name: hashlib.sha256((base / name).read_bytes()).hexdigest()
            for name in ("matrix_run.py", "matrix_client.py", "matrix_monitor.py", "prepare_corpora.py")
            if (base / name).is_file()}


def run_identity(config, corpus_hashes):
    return digest({"config": config, "corpora": corpus_hashes, "code": code_hashes(), "version": VERSION})


def read_messages(path):
    records = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if "messages" in item:
            messages = item["messages"]
        elif "prompt" in item:
            messages = [{"role": "user", "content": item["prompt"]}]
        elif "conversations" in item:
            roles = {"human": "user", "gpt": "assistant", "system": "system"}
            messages = [{"role": roles.get(t.get("from"), t.get("from", "user")), "content": t["value"]}
                        for t in item["conversations"]]
        else:
            raise ValueError(f"{path}:{line_no} 缺 messages/prompt/conversations")
        if not messages or any(not isinstance(t.get("content"), str) or
                               t.get("role") not in ("system", "user", "assistant", "tool") for t in messages):
            raise ValueError(f"{path}:{line_no} 仅支持非空文本消息列表")
        records.append({"messages": messages, "hash": digest(messages), "line": line_no})
    if not records:
        raise ValueError("空语料：" + str(path))
    return records


class Corpora:
    def __init__(self, config, inventory):
        self.config, self.inventory = config, inventory
        self.tokenizer = None
        self.cache = {}

    def load(self, condition):
        key = condition["content"] + ":" + str(condition["isl_tokens"])
        inv = self.inventory[key]
        if inv.get("error"):
            raise ValueError(inv["error"])
        if hashlib.sha256(Path(inv["path"]).read_bytes()).hexdigest() != inv["sha256"]:
            raise RuntimeError("语料在运行期间变化，必须使用新运行目录")
        generation = condition["generation"]
        cache_key = key + digest(generation) + ":" + str(condition["osl_tokens"])
        if cache_key in self.cache:
            return self.cache[cache_key]
        if self.tokenizer is None:
            if self.config["server"].get("tokenizer_kind") == "deepseek_v4":
                from prepare_corpora import load_local_tokenizer
                self.tokenizer = load_local_tokenizer(self.config["server"]["tokenizer_path"])
            else:
                from transformers import AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.config["server"]["tokenizer_path"], local_files_only=True, trust_remote_code=False)
        records = read_messages(inv["path"])
        kwargs = generation.get("chat_template_kwargs", {})
        for record in records:
            if self.config["server"].get("tokenizer_kind") == "deepseek_v4":
                from prepare_corpora import count_messages
                n = count_messages(self.tokenizer, record["messages"], kwargs)
            else:
                tokens = self.tokenizer.apply_chat_template(record["messages"], tokenize=True,
                                                            add_generation_prompt=True, **kwargs)
                n = len(tokens)
            if abs(n - condition["isl_tokens"]) > self.config["measurement"]["isl_tolerance_tokens"]:
                raise ValueError(f"{inv['path']}:{record['line']} 实际模板后 ISL={n}，目标={condition['isl_tokens']}")
            if n + condition["osl_tokens"] > self.config["server"]["max_model_len"]:
                raise ValueError("实际 ISL+OSL 超过服务上下文上限")
            record["prompt_tokens"] = n
        self.cache[cache_key] = records
        return records


class MetricSampler:
    def __init__(self, config):
        self.config, self.samples = config, []
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        from matrix_monitor import scrape_metrics
        def sample():
            s = self.config["server"]
            while not self.stop_event.is_set():
                self.samples.append(scrape_metrics(s["url"], s["model"]))
                self.stop_event.wait(self.config["isolation"]["metrics_interval_s"])
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()
        return self.samples


def idle(config):
    from matrix_monitor import wait_idle
    s, i = config["server"], config["isolation"]
    return wait_idle(s["url"], s["model"], i["quiet_s"], i["idle_timeout_s"], i["poll_s"])


def settle(config):
    """静默 -> 冷却 -> 再确认静默；不调用任何重置服务/缓存的接口。"""
    from matrix_monitor import GpuSampler
    i = config["isolation"]
    evidence = {"before": idle(config), "cooldown_s": i["cooldown_s"]}
    if i["cooldown_s"]:
        time.sleep(i["cooldown_s"])
    if i.get("max_start_temp_c") is not None:
        deadline = time.monotonic() + i["idle_timeout_s"]
        while True:
            sampler = GpuSampler(i["gpu_ids"], i["gpu_interval_s"])
            sampler.start()
            time.sleep(i["gpu_interval_s"])
            gpu = sampler.stop()
            temperatures = [r.get("temperature_c", {}).get("max") for r in gpu.get("per_gpu", {}).values()]
            if (not gpu.get("complete") or len(temperatures) != len(i["gpu_ids"])
                    or not temperatures or any(v is None for v in temperatures)):
                raise RuntimeError("无法读取温度，不能证实指定的起始温度条件")
            evidence["start_gpu"] = gpu
            if max(temperatures) <= i["max_start_temp_c"]:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("GPU 未达到起始温度门限，停止后续发压")
            time.sleep(i["poll_s"])
    evidence["after"] = idle(config) if i["cooldown_s"] or i.get("max_start_temp_c") is not None else evidence["before"]
    evidence["physical_reset"] = False
    evidence["limitation"] = "不清全局前缀缓存，不重启服务；盐隔离不等于物理显存/硬件缓存复位。"
    return evidence


def payload_for(config, condition, record, salt, max_tokens=None):
    body = {**condition["generation"], "model": config["server"]["model"],
            "messages": record["messages"], "max_tokens": max_tokens or condition["osl_tokens"],
            "stream": True, "cache_salt": salt,
            "stream_options": {"include_usage": True}}
    if config["measurement"]["continuous_usage"]:
        body["stream_options"]["continuous_usage_stats"] = True
    if config["measurement"].get("legacy_anchor_payload"):
        body.pop("cache_salt", None)
        body.pop("top_p", None)
        body["stream_options"] = {"include_usage": True}
    return body


def cache_checks(config, condition, delta):
    hits = delta.get("counters", {}).get("prefix_hits")
    queries = delta.get("counters", {}).get("prefix_queries")
    ratio = hits / queries if hits is not None and queries is not None and queries > 0 else None
    errors = []
    if ratio is None:
        errors.append("cache_state_unverified:missing_prefix_counters")
    elif condition["cache_state"] == "cold" and hits != 0:
        errors.append("cold_prefix_cache_hit_detected")
    elif condition["cache_state"] == "warm" and ratio < config["isolation"]["min_warm_hit_ratio"]:
        errors.append("warm_hit_ratio_below_declared_threshold")
    return {"hit_ratio": ratio, "verified": not errors, "errors": errors}


class RoundIsolationError(RuntimeError):
    def __init__(self, message, partial_result):
        super().__init__(message)
        self.partial_result = partial_result


def execute_round(config, case, records, phase, round_no, identity, attempt):
    from matrix_client import run_round, stream_request, summarize_round
    from matrix_monitor import GpuSampler, metrics_delta, scrape_metrics
    condition = case["condition"]
    s, m, i = config["server"], config["measurement"], config["isolation"]
    isolation = settle(config)
    namespace = digest({"run": identity, "case": case["id"], "phase": phase,
                        "round": round_no, "attempt": attempt})
    prime = []
    if condition["cache_state"] == "warm":
        for index, record in enumerate(records):
            response = stream_request(s["url"], payload_for(config, condition, record, namespace, 1),
                                      m["timeout_s"], request_id="prime-" + str(index))
            prime.append(response)
            if not response["success"]:
                # 客户端失败后也不能直接发下一个点，必须确认服务端排空。
                idle(config)
                return {"status": "failed", "reason": ["warm_prime_failed"], "prime": prime,
                        "isolation": isolation}
        # 预填充也会升温，实际测量前重新核验起始条件；不会清缓存。
        try:
            isolation["after_prime"] = settle(config)
        except Exception as exc:
            raise RoundIsolationError(str(exc), {"prime": prime, "isolation": isolation}) from exc
    def factory(index):
        record = records[index % len(records)]
        salt = namespace if condition["cache_state"] == "warm" else namespace + "-" + str(index)
        return payload_for(config, condition, record, salt)
    before = scrape_metrics(s["url"], s["model"])
    counters = before.get("counters", {})
    if (not before.get("available") or any(counters.get(k) is None
            for k in ("success", "prefix_hits", "prefix_queries"))):
        raise RoundIsolationError("测量前缺少计量/缓存指标，停止发压",
                                  {"prime": prime, "isolation": isolation, "server_before": before})
    gpu = GpuSampler(i["gpu_ids"], i["gpu_interval_s"])
    metrics = MetricSampler(config)
    gpu.start()
    metrics.start()
    execution_error = None
    result = None
    try:
        arrival = dict(condition["arrival"])
        if arrival["mode"] == "sequential":
            arrival["mode"] = "closed-loop"
        duration = m["warmup_duration_s"] if phase == "warmup" else m["duration_s"]
        policy = {}
        if phase == "formal":
            if m.get("min_duration_s") is not None:
                policy.update(min_duration_s=m["min_duration_s"],
                              min_successful_requests=m["min_requests"],
                              check_interval_s=m.get("check_interval_s", 10))
            if m.get("target_requests") is not None:
                policy["target_requests"] = m["target_requests"]
        result = run_round(s["url"], factory, condition["concurrency"], arrival, duration,
                           m["max_requests"], m["timeout_s"],
                           seed=m["seed"] + round_no, **policy)
    except (Exception, KeyboardInterrupt) as exc:
        execution_error = exc
        result = getattr(exc, "partial_result", None)
    finally:
        gpu_result = gpu.stop()
        metrics_result = metrics.stop()
    # 必须等待服务端计数落定，排空时间独立，不扩展客户端吞吐分母。
    partial = {"raw": result, "gpu": gpu_result, "server_samples": metrics_result,
               "server_before": before, "isolation": isolation, "prime": prime}
    try:
        isolation["after_round"] = idle(config)
    except Exception as exc:
        raise RoundIsolationError("测量后隔离失败：" + str(exc), partial) from exc
    if execution_error is not None:
        raise RoundIsolationError("本轮中断：" + str(execution_error), partial) from execution_error
    after = isolation["after_round"]["last_metrics"]
    delta = metrics_delta(before, after)
    summary = summarize_round(result, m["window_s"])
    cache = cache_checks(config, condition, delta)
    errors = list(cache["errors"])
    prompt_mismatches = []
    lookup = {record["hash"]: record for record in records}
    for request in result["requests"]:
        messages = request.get("request_payload", {}).get("messages")
        match = lookup.get(digest(messages))
        if match is None or request.get("prompt_tokens") != match["prompt_tokens"]:
            prompt_mismatches.append(request["request_id"])
    if prompt_mismatches:
        errors.append("server_prompt_usage_differs_from_local_chat_template")
    if any(not r.get("success") for r in result["requests"]) or not result["requests"]:
        errors.append("request_or_measurement_failure")
    server_success = delta.get("counters", {}).get("success")
    own_success = sum(r.get("request_ok", False) for r in result["requests"])
    if server_success is None:
        errors.append("exclusive_service_unverified:missing_success_counter")
    elif server_success != own_success:
        errors.append("service_counter_mismatch:possible_other_requests_or_counter_semantics")
    limitations = []
    if result["request_budget_exhausted"]:
        limitations.append("request_budget_exhausted_before_full_interval")
    if len(result["requests"]) < m["min_requests"]:
        limitations.append("insufficient_request_samples")
    if result["client_dropped"]:
        limitations.append("offered_rate_not_fully_admitted")
    valid_requests = sum(bool(r.get("success")) for r in result["requests"])
    insufficient = []
    if phase == "formal":
        if valid_requests < m["min_requests"]:
            insufficient.append("minimum_valid_requests_not_met")
        if m.get("target_requests") is not None and valid_requests < m["target_requests"]:
            insufficient.append("fixed_request_target_not_met")
        if result.get("request_budget_exhausted"):
            insufficient.append("admission_request_budget_exhausted")
        if condition["arrival"]["mode"] in ("closed-loop", "sequential") and result["max_inflight"] < .9 * condition["concurrency"]:
            insufficient.append("requested_concurrency_not_reached")
    # Store each complete input once, in inputs.json. Preserve a stable reference
    # and all generation parameters per request, including failures and priming.
    for request in result["requests"] + prime:
        payload = request.get("request_payload")
        if payload and "messages" in payload:
            request["messages_ref"] = {"file": "inputs.json", "hash": digest(payload["messages"])}
            request["request_payload"] = {k: v for k, v in payload.items() if k != "messages"}
    accepted = delta.get("counters", {}).get("accepted_tokens")
    drafted = delta.get("counters", {}).get("draft_tokens")
    summary["acceptance_ratio"] = accepted / drafted if accepted is not None and drafted else None
    summary["prefix_hit_ratio"] = cache["hit_ratio"]
    legacy_tpots = [1000 * (r["t_end"] - r["t_first"]) / (r["completion_tokens"] - 1)
                    for r in result["requests"] if r.get("success") and r["completion_tokens"] > 1]
    summary["legacy_tpot_mean_ms"] = statistics.mean(legacy_tpots) if legacy_tpots else None
    summary["legacy_decode_tps"] = 1000 / statistics.mean(legacy_tpots) if legacy_tpots and statistics.mean(legacy_tpots) > 0 else None
    return {"status": "failed" if errors else "insufficient" if insufficient else "completed", "reason": errors + insufficient,
            "condition": condition, "phase": phase, "round": round_no,
            "summary": summary, "raw": result, "prime": prime, "isolation": isolation,
            "cache": cache, "server_before": before, "server_after": after,
            "server_delta": delta, "server_samples": metrics_result,
            "gpu": gpu_result, "prompt_mismatches": prompt_mismatches,
            "quality_limitations": limitations,
            "measurement_valid": not errors, "sample_sufficient": not errors and not insufficient,
            "steady_state_verdict": "not_established"}


@contextlib.contextmanager
def run_lock(config, outdir):
    import fcntl
    # 同一台压测机上的同一服务串行执行，包括不同结果目录。
    key = digest(config["server"]["url"])[:24]
    with open(Path(tempfile.gettempdir()) / ("matrix-service-" + key + ".lock"), "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("本机已有矩阵任务占用同一服务；不并行发压") from exc
        with open(Path(outdir) / ".run.lock", "a") as g:
            fcntl.flock(g, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield


def runtime_requirements(config):
    s = config["server"]
    missing = []
    if s.get("max_model_len") is None:
        missing.append("server.max_model_len")
    if s.get("cache_salt_supported") is not True:
        missing.append("server.cache_salt_supported=true（须确认当前服务支持）")
    fp = s.get("fingerprint", {})
    for key in ("model_revision", "framework_revision", "launch_config"):
        if not fp.get(key):
            missing.append("server.fingerprint." + key)
    return missing


def completed_artifact(out, item, identity, cid, phase, number):
    """续跑和汇总共同使用，不能仅凭 progress 中的状态跳过。"""
    if not item.get("file"):
        return None
    path = (Path(out) / item["file"]).resolve()
    if not path.is_relative_to(Path(out).resolve()) or not path.is_file():
        return None
    try:
        with (gzip.open(path, "rt", encoding="utf-8") if path.name.endswith(".gz") else path.open()) as f:
            value = json.load(f)
    except (OSError, ValueError, EOFError):
        return None
    expected = {"identity": identity, "case_id": cid, "phase": phase, "round": number}
    if any(value.get(k) != v for k, v in expected.items()):
        return None
    if value.get("status") == "completed" and ("summary" not in value or "raw" not in value):
        return None
    return value


def round_targets(config, outdir):
    path = Path(outdir) / "repeat_targets.json"
    return json.loads(path.read_text()) if path.exists() else {}


def run_matrix(config, outdir, selected=None, max_cases=None, additional_rounds=0, retry_terminal=False):
    out = Path(outdir)
    write_plan(config, out)
    missing = runtime_requirements(config)
    if missing:
        atomic_json(out / "preflight.json", {"status": "blocked", "missing": missing})
        raise ValueError("尚未确认运行条件：" + ", ".join(missing))
    manifest_path = config["server"].get("verified_manifest")
    if manifest_path:
        from snapshot_sota import capture_manifest, verify_manifest
        current = capture_manifest(config["server"]["url"])
        expected = json.loads(Path(manifest_path).read_text())
        verdict = verify_manifest(current, expected)
        if verdict:
            raise ValueError("服务身份漂移，不能继续同一基线：" + canonical(verdict))
    inventory = corpus_inventory(config)
    identity = run_identity(config, inventory)
    run_file = out / "run.json"
    if run_file.exists() and json.loads(run_file.read_text())["identity"] != identity:
        raise ValueError("配置、语料、程序或服务指纹已变化；不能混合续跑，请用新目录")
    with run_lock(config, out):
        atomic_json(run_file, {"identity": identity, "version": VERSION,
                              "corpora": inventory, "code": code_hashes(),
                              "fingerprint_source": "operator_supplied_not_server_verified"})
        progress_path = out / "progress.json"
        progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
        cases = list(iter_cases(config))
        if config["execution"]["order"] == "shuffle":
            random.Random(config["execution"]["seed"]).shuffle(cases)
        all_ids = {c["id"] for c in cases}
        if selected and not selected <= all_ids:
            raise ValueError("--only 含计划中不存在的 case id")
        targets = round_targets(config, out)
        if additional_rounds:
            if not selected:
                raise ValueError("追加复核轮次必须显式 --only 指定测点")
            for cid in selected:
                targets[cid] = targets.get(cid, config["measurement"]["repeats"]) + additional_rounds
            atomic_json(out / "repeat_targets.json", targets)
            with (out / "schedule_changes.jsonl").open("a") as f:
                f.write(canonical({"at": time.time(), "additional_rounds": additional_rounds,
                                   "case_ids": sorted(selected), "identity": identity}) + "\n")
        corpora = Corpora(config, inventory)
        visits = 0
        for case in cases:
            cid = case["id"]
            if case["status"] == "excluded" or (selected and cid not in selected):
                continue
            target = targets.get(cid, config["measurement"]["repeats"])
            state = progress.setdefault(cid, {"rounds": {}, "status": "pending"})
            terminal = {"completed", "failed", "insufficient"}
            if state["status"] == "completed" or (not retry_terminal and state["status"] in terminal):
                valid = [completed_artifact(out, state["rounds"].get(f"formal-{n:03d}", {}),
                                            identity, cid, "formal", n)
                         for n in range(1, target + 1)]
                if all(r and (r.get("status") == "completed" or
                              (not retry_terminal and r.get("status") in terminal)) for r in valid):
                    continue
                state["status"] = "pending"
            if max_cases is not None and visits >= max_cases:
                break
            visits += 1
            try:
                records = corpora.load(case["condition"])
            except (OSError, ValueError, ImportError) as exc:
                state.update(status="blocked", reason=str(exc))
                atomic_json(progress_path, progress)
                print(cid, "blocked:", exc, flush=True)
                continue
            case_dir = out / "cases" / cid
            atomic_json(case_dir / "inputs.json", records)
            m = config["measurement"]
            # 续跑时重新预热；warmup永不替代正式轮次。
            work = [("warmup", n) for n in range(1, m["warmup_rounds"] + 1)]
            work += [("formal", n) for n in range(1, target + 1)]
            state["status"] = "running"
            for phase, number in work:
                key = f"{phase}-{number:03d}"
                previous = state["rounds"].get(key, {})
                if phase == "formal" and (previous.get("status") == "completed" or
                                           (not retry_terminal and previous.get("status") in terminal)):
                    valid = completed_artifact(out, previous, identity, cid, phase, number)
                    if valid and (valid.get("status") == "completed" or
                                  (not retry_terminal and valid.get("status") in terminal)):
                        continue
                attempt = uuid.uuid4().hex
                suffix = ".json.gz" if m.get("compress_artifacts", False) else ".json"
                relative = str(Path("cases") / cid / (key + "-" + attempt + suffix))
                state["rounds"][key] = {"status": "running", "file": relative}
                atomic_json(progress_path, progress)
                print(cid, phase, number, canonical(case["condition"]), flush=True)
                try:
                    result = execute_round(config, case, records, phase, number, identity, attempt)
                except (Exception, KeyboardInterrupt) as exc:
                    # 无法证实服务端已排空时，停止全局编排，绝不立即进入下一点。
                    result = {**(getattr(exc, "partial_result", None) or {}),
                              "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "blocked",
                              "reason": [str(exc)], "identity": identity, "case_id": cid,
                              "phase": phase, "round": number, "attempt": attempt}
                    atomic_json(out / relative, result)
                    state["rounds"][key]["status"] = result["status"]
                    state["status"] = result["status"]
                    atomic_json(progress_path, progress)
                    raise
                result.update(identity=identity, case_id=cid, attempt=attempt, phase=phase, round=number)
                atomic_json(out / relative, result)
                state["rounds"][key]["status"] = result["status"]
                atomic_json(progress_path, progress)
                if phase == "warmup" and result["status"] != "completed":
                    state.update(status="blocked", reason="warmup_failed; formal rounds not attempted")
                    break
            else:
                formal = [state["rounds"].get(f"formal-{n:03d}", {}).get("status")
                          for n in range(1, target + 1)]
                state["status"] = ("completed" if all(x == "completed" for x in formal)
                                   else "insufficient" if all(x in ("completed", "insufficient") for x in formal)
                                   else "failed")
            atomic_json(progress_path, progress)
        return report(out)


def report(outdir):
    out = Path(outdir)
    config = json.loads((out / "config.json").read_text())
    cases = list(iter_cases(config))
    progress = json.loads((out / "progress.json").read_text()) if (out / "progress.json").exists() else {}
    accounting = {"theoretical": len(cases), "excluded": 0, "planned": 0,
                  "completed": 0, "failed": 0, "blocked": 0, "pending": 0, "insufficient": 0,
                  "formal_completed": 0, "formal_failed": 0, "formal_unfinished": 0,
                  "formal_insufficient": 0, "formal_target": 0, "replicated_stable": 0}
    rows = []
    evidence_rows = []
    targets = round_targets(config, out)
    run_meta = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else {}
    for case in cases:
        if case["status"] == "excluded":
            accounting["excluded"] += 1
            continue
        accounting["planned"] += 1
        state = progress.get(case["id"], {})
        status = state.get("status", "pending")
        if status not in ("completed", "failed", "blocked", "insufficient"):
            status = "pending"
        rounds = []
        target = targets.get(case["id"], config["measurement"]["repeats"])
        accounting["formal_target"] += target
        for n in range(1, target + 1):
            item = state.get("rounds", {}).get(f"formal-{n:03d}", {})
            result = completed_artifact(out, item, run_meta.get("identity"), case["id"], "formal", n)
            if result and result.get("status") == "completed":
                accounting["formal_completed"] += 1
                rounds.append(result)
            elif result and result.get("status") == "failed":
                accounting["formal_failed"] += 1
            elif result and result.get("status") == "insufficient":
                accounting["formal_insufficient"] += 1
            else:
                accounting["formal_unfinished"] += 1
            if result:
                s = result.get("summary", {})
                evidence_rows.append({"case_id": case["id"], "round": n, "status": result["status"],
                    "file": item.get("file"), "reason": canonical(result.get("reason", [])),
                    **{key: s.get(key) for key in ("offered", "admitted", "successful", "output_tps",
                       "timeout_pct", "request_failure_pct", "measurement_failure_pct", "client_drop_pct",
                       "offered_qps", "admitted_qps", "acceptance_ratio", "prefix_hit_ratio")}})
        if status == "completed" and len(rounds) != target:
            status = "pending"
        accounting[status] += 1
        tps = [r["summary"]["output_tps"] for r in rounds]
        median = statistics.median(tps) if tps else None
        cv = statistics.stdev(tps) / statistics.mean(tps) * 100 if len(tps) > 1 and statistics.mean(tps) else None
        repeat_stable = status == "completed" and len(tps) == target and len(tps) >= 3 and cv is not None and cv <= 5
        accounting["replicated_stable"] += repeat_stable
        row = {"case_id": case["id"], "status": status,
               **{k: canonical(v) if isinstance(v, dict) else v for k, v in case["condition"].items()},
               "formal_completed": len(rounds), "output_tps_median": median,
               "formal_target": target, "replicated_stable": repeat_stable,
               "output_tps_cv_pct": cv, "saturation": "not_established"}
        row["state_reason"] = canonical(state.get("reason"))
        for metric in ("ttft_ms", "e2e_ms", "decode_conventional_tps", "decode_exact_tps"):
            values = [r["summary"].get(metric, {}).get("p50") for r in rounds]
            values = [v for v in values if v is not None]
            row["median_of_round_" + metric + "_p50"] = statistics.median(values) if values else None
        for metric in ("success_pct", "client_drop_pct", "offered_qps", "admitted_qps", "max_inflight",
                       "acceptance_ratio", "prefix_hit_ratio"):
            values = [r["summary"].get(metric) for r in rounds]
            values = [v for v in values if v is not None]
            row["median_of_round_" + metric] = statistics.median(values) if values else None
        legacy = [r["summary"].get("legacy_tpot_mean_ms") for r in rounds]
        legacy = [v for v in legacy if v is not None and v > 0]
        row["legacy_decode_from_mean_tpot_tps"] = 1000 / statistics.mean(legacy) if legacy else None
        for metric in ("ttft_ms", "e2e_ms", "client_lag_s"):
            values = [r["summary"].get(metric, {}).get("p95") for r in rounds]
            values = [v for v in values if v is not None]
            row["median_of_round_" + metric + "_p95"] = statistics.median(values) if values else None
        row["quality_limitations"] = canonical(sorted({v for r in rounds for v in r.get("quality_limitations", [])}))
        for metric in ("prompt_tokens", "completion_tokens", "tpot_conventional_ms"):
            values = [r["summary"].get(metric, {}).get("mean") for r in rounds]
            values = [v for v in values if v is not None]
            row["mean_of_round_" + metric + "_mean"] = statistics.mean(values) if values else None
        for metric in ("ttft_ms", "e2e_ms"):
            values = [r["summary"].get(metric, {}).get("p99") for r in rounds]
            values = [v for v in values if v is not None]
            row["median_of_round_" + metric + "_p99"] = statistics.median(values) if values else None
        rows.append(row)
    accounting["coverage_complete"] = accounting["completed"] == accounting["planned"]
    accounting["identity"] = run_meta.get("identity")
    accounting["saturation"] = "not_established"
    accounting["saturation_note"] = "全量覆盖不等于饱和；须在同负载曲线上验证平台、重复稳定性、服务端排队及客户端未限流。"
    assert accounting["theoretical"] - accounting["excluded"] == accounting["planned"]
    assert accounting["planned"] == sum(accounting[k] for k in ("completed", "failed", "blocked", "pending", "insufficient"))
    assert accounting["formal_target"] == sum(
        accounting[k] for k in ("formal_completed", "formal_failed", "formal_unfinished", "formal_insufficient"))
    atomic_json(out / "coverage.json", accounting)
    if rows:
        with (out / "summary.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if evidence_rows:
        with (out / "round_evidence.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(evidence_rows[0]))
            writer.writeheader()
            writer.writerows(evidence_rows)
    return accounting


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="JSON配置；显式指定但不存在时报错")
    parser.add_argument("--out", default="matrix-results", help="本次结果目录，不混用配置")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true", help="只生成完整计划，不访问服务/tokenizer")
    action.add_argument("--run", action="store_true", help="按计划实际运行；自动续跑未完成正式轮")
    action.add_argument("--report", action="store_true", help="从保存的原始轮次重建报告")
    action.add_argument("--write-config", metavar="PATH", help="写出完整JSON配置示例")
    parser.add_argument("--only", help="仅执行逗号分隔的case id；其余仍在覆盖账本标为未执行")
    parser.add_argument("--max-cases", type=int, help="本次最多处理几个测点，仅分批，不删减完整计划")
    parser.add_argument("--additional-rounds", type=int, default=0,
                        help="为 --only 测点追加目标轮次，调度留账，不改变基线身份")
    parser.add_argument("--retry-terminal", action="store_true", help="显式重试已有失败/证据不足轮；默认首遍保留这些边界证据")
    args = parser.parse_args(argv)
    if args.report:
        print(json.dumps(report(args.out), ensure_ascii=False, indent=2))
        return 0
    config = json.loads(Path(args.config).read_text()) if args.config else default_config()
    validate_config(config)
    if args.write_config:
        if Path(args.write_config).exists():
            raise ValueError("配置文件已存在，不覆盖")
        atomic_json(args.write_config, config)
        return 0
    if args.max_cases is not None and args.max_cases <= 0:
        raise ValueError("--max-cases 必须为正整数")
    if args.additional_rounds < 0 or (args.additional_rounds and (not args.run or not args.only)):
        raise ValueError("--additional-rounds 须为正数且配合 --run --only")
    if args.run:
        selected = set(args.only.split(",")) if args.only else None
        result = run_matrix(config, args.out, selected, args.max_cases, args.additional_rounds, args.retry_terminal)
    else:
        result = write_plan(config, args.out)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, RuntimeError) as exc:
        print("停止：" + str(exc), file=sys.stderr)
        sys.exit(2)
