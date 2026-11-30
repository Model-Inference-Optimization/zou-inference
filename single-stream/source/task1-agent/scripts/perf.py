#!/usr/bin/env python3
"""
perf.py v7 — 后端无关的 LLM 推理评测 + 质量回归工具

目标场景：4× RTX PRO 6000（sm_120 Blackwell，96GB/卡）+ DeepSeek-V4-Flash-0731
（284B MoE / FP4+FP8 混合 / 1M 原生上下文 / 可开 DSpark 投机解码）。
工具本身后端与硬件无关，但默认值对齐这台机器。

设计参考（2026 年 SOTA）：
  · arXiv:2609.23130 —— SLO-goodput 为核心、workload 多样性、bottleneck 迁移
  · GuideLLM v0.8.0 —— SLO 约束找最大并发、agent trace 回放、knee detection
  · MLPerf Inference v5.0 —— offline/server/single-stream 场景、target percentile
  · vLLM bench serve —— 分位数口径对齐（本工具用自带流式客户端，可跨引擎）

核心能力：
  1. 后端无关：自带 OpenAI 流式客户端，vLLM/SGLang/DeepInfer/TGI/llama.cpp/NIM 通用
  2. 场景：single-stream / closed-loop / offline / server(开环 Poisson)
  3. workload：fixed / random / mix / prefix(共享前缀) / trace(JSONL 回放，长上下文)
  4. 指标：TTFT/TPOT/ITL/E2EL 各分位数 + 吞吐 + goodput + 非稳态漂移 + 能效 tokens/J
  5. 质量回归：投机解码/量化可能"更快但更蠢"，内置抽检 + 退化循环检测
  6. 指纹：硬件(sm_120/卡数/驱动) + 并行/量化 + 脚本自指纹 + 服务 uptime
  7. 健壮：文件锁、SIGINT、断点续跑、预算、磁盘检查、数据自检、离线 selftest(含 mock 服务器)

用法：
  python3 perf.py run final --scenario closed-loop --conc 8 --prompts 200 --in-len 1024 --out-len 512
  python3 perf.py run sweep --scenario offline --band "600:8,16,32,64" --repeat 8
  python3 perf.py run svc --scenario server --rate 4 --prompts 300 --slo-ttft 2000
  python3 perf.py run replay --scenario offline --trace trace.jsonl
  python3 perf.py analyze [--label x]
  python3 perf.py compare A B
  python3 perf.py qa baseline
  python3 perf.py report A B
  python3 perf.py selftest
  python3 perf.py pack
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import shutil
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJ = Path(os.environ.get("PROJ", Path.home() / "aiinfra"))
OUT = Path(os.environ.get("PERF_OUT", PROJ / "task1" / "outputs" / "bench"))
START_SH = Path(os.environ.get("START_SH", PROJ / "task1-agent" / "scripts" / "start-dspark.sh"))
MODEL_DIR = PROJ / "models" / "DeepSeek-V4-Flash-0731"

CODE_PROMPT = (
    "Write a complete, production-quality Python module that implements a "
    "thread-safe LRU cache with TTL expiry. Include: the full class with type "
    "hints, __getitem__/__setitem__/__delitem__, a background sweeper thread, "
    "explicit locking, a stats() method returning hits/misses/evictions, and "
    "pytest unit tests covering eviction order, TTL expiry, and concurrent "
    "access. Output only code."
)
URL = os.environ.get("URL", "http://127.0.0.1:8001")
MODEL = os.environ.get("MODEL", "deepseek-v4-flash")

RUNS_CSV = OUT / "runs.csv"
QA_CSV = OUT / "qa.csv"
LOCK = OUT / ".perf.lock"
KB = 1024
_T_STOP = False


# ============================================================================
# 基础工具
# ============================================================================
def say(*args, **kwargs) -> None:
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(p: Path, n: int = 12) -> str:
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()[:n]
    except OSError:
        return "missing"


def sh(cmd: list[str], timeout: int = 15) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "").strip()
    except Exception:
        return ""


def gpu_info() -> dict:
    """硬件指纹：型号、数量、显存、驱动、计算能力。"""
    o = sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader,nounits"])
    if not o:
        return {"ngpu": 0, "driver": "", "model": "", "sm": "", "mem_mib": 0}
    lines = [ln for ln in o.splitlines() if ln.strip()]
    parts = [p.strip() for p in lines[0].split(",")]
    return {"ngpu": len(lines), "driver": parts[2] if len(parts) > 2 else "",
            "model": parts[0] if parts else "",
            "sm": parts[3] if len(parts) > 3 else "",
            "mem_mib": parts[1] if len(parts) > 1 else 0}


def config_fp() -> dict:
    fp = {"start_sh": sha256_file(START_SH), "self": sha256_file(Path(__file__))}
    try:
        txt = START_SH.read_text()
        args = [ln.strip().rstrip("\\").strip()
                for ln in txt.splitlines() if ln.strip().startswith("-")]
        fp["args"] = hashlib.sha256("\n".join(args).encode()).hexdigest()[:12]
        fp["n_args"] = len(args)
        fp["parallel"] = [a.split("=")[-1] for a in args
                          if a.startswith(("--tensor-parallel-size", "--pipeline-parallel-size",
                                           "--data-parallel-size"))]
        fp["ep"] = "--enable-expert-parallel" in "\n".join(args)
    except OSError:
        fp["args"], fp["n_args"], fp["parallel"], fp["ep"] = "missing", 0, [], False
    # 框架版本
    vllm_ver = sh(["vllm", "--version"])
    fp["vllm"] = vllm_ver.splitlines()[0] if vllm_ver else shutil.which("vllm") or ""
    # 实际使用的卡数：优先 start.sh 里的 CUDA_VISIBLE_DEVICES
    used = 0
    dev_list = []
    try:
        for ln in START_SH.read_text().splitlines():
            if "CUDA_VISIBLE_DEVICES" in ln:
                val = ln.split("=", 1)[1].split("#")[0].strip().strip('"').strip("'")
                dev_list = [x.strip() for x in val.split(",") if x.strip()]
                used = len(dev_list)
                break
    except OSError:
        pass
    fp["ngpu_used"] = used
    fp["devices"] = dev_list
    # 模型量化字段
    try:
        mcfg = json.loads((MODEL_DIR / "config.json").read_text())
        qk = [k for k in mcfg if "quant" in k.lower() or "dtype" in k.lower()
              or "sparse" in k.lower()]
        fp["model_quant"] = {k: mcfg[k] for k in qk
                             if not isinstance(mcfg[k], (dict, list))}
        fp["n_experts"] = mcfg.get("num_experts") or mcfg.get("n_routed_experts") or ""
        fp["dspark"] = any("dspark" in k.lower() for k in mcfg)
    except Exception:
        fp["model_quant"], fp["n_experts"], fp["dspark"] = {}, "", False
    fp.update(gpu_info())
    return fp


def service_uptime() -> str:
    pid = sh(["pgrep", "-u", os.environ.get("USER", ""), "-f", "vllm serve"]).split()
    if not pid:
        return ""
    return sh(["ps", "-o", "etimes=", "-p", pid[0]]).strip()


def service_ok(timeout: int = 5) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(f"{URL}/v1/models", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def lock_or_die():
    OUT.mkdir(parents=True, exist_ok=True)
    fh = open(LOCK, "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        say(f"[ERR] 已有 perf.py 在跑（锁 {LOCK}）。确认没有则删除该文件。")
        sys.exit(2)
    return fh


def install_sigint():
    def handler(signum, frame):
        global _T_STOP
        if _T_STOP:
            say("\n[!] 再次 Ctrl+C 强制退出")
            sys.exit(130)
        _T_STOP = True
        say("\n[!] 收到中断，当前批次结束后停止（再按一次强退）")
    signal.signal(signal.SIGINT, handler)


class PeakCounter:
    """线程安全的在途请求峰值计数，用于验证真实并发。"""

    def __init__(self):
        import threading
        self._n = 0
        self.peak = 0
        self._lock = threading.Lock()

    def enter(self):
        with self._lock:
            self._n += 1
            if self._n > self.peak:
                self.peak = self._n

    def leave(self):
        with self._lock:
            self._n -= 1

    def reset(self):
        with self._lock:
            self._n = 0
            self.peak = 0

    @property
    def inflight(self):
        return self._n


_PEAK = PeakCounter()


class PowerSampler:
    """后台采样全部 GPU 总功耗，用于能效 tokens/J。"""

    def __init__(self, interval: float = 1.0, indices: str = ""):
        self.interval, self.samples, self._stop = interval, [], [False]
        self.indices = indices          # 形如 "4,5,6,7"；空=不指定
        self._t = None

    def start(self):
        import threading

        def loop():
            while not self._stop[0]:
                cmd = ["nvidia-smi", "--query-gpu=power.draw",
                       "--format=csv,noheader,nounits"]
                if self.indices:
                    cmd += ["-i", self.indices]
                o = sh(cmd)
                try:
                    vals = [float(x) for x in o.replace("\n", ",").split(",") if x.strip()]
                    if vals:
                        self.samples.append(sum(vals))
                except (ValueError, IndexError):
                    pass
                time.sleep(self.interval)

        self._t = threading.Thread(target=loop, daemon=True)
        self._t.start()

    def stop(self) -> dict:
        self._stop[0] = True
        if self._t:
            self._t.join(timeout=2)
        if not self.samples:
            return {"total_w": 0.0, "n": 0}
        return {"total_w": statistics.mean(self.samples), "n": len(self.samples)}


# ============================================================================
# 统计
# ============================================================================
T959 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365,
        9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201, 13: 2.179, 14: 2.160,
        15: 2.145, 16: 2.131, 17: 2.120, 18: 2.110, 19: 2.101, 20: 2.093}


def percentile(v: list[float], p: float) -> float:
    if not v:
        return 0.0
    s = sorted(v)
    k = (len(s) - 1) * p
    f, c = math.floor(k), math.ceil(k)
    return s[int(k)] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def stats(vals: list[float]) -> dict:
    v = [x for x in vals if x and x > 0]
    if not v:
        return {"n": 0, "med": 0.0, "mean": 0.0, "sd": 0.0, "cv": 0.0,
                "ci": 0.0, "min": 0.0, "max": 0.0, "outliers": 0}
    n = len(v)
    med = statistics.median(v)
    mean = statistics.mean(v)
    sd = statistics.stdev(v) if n > 1 else 0.0
    t = T959.get(n, 1.96)
    ci = t * sd / math.sqrt(n) if n > 1 else 0.0
    mad = statistics.median([abs(x - med) for x in v]) or 1e-9
    out = sum(1 for x in v if abs(x - med) / (1.4826 * mad) > 3.5)
    return {"n": n, "med": med, "mean": mean, "sd": sd,
            "cv": sd / mean * 100 if mean else 0.0, "ci": ci,
            "min": min(v), "max": max(v), "outliers": out}


def kneedle(xs: list[float], ys: list[float]) -> int | None:
    if len(xs) < 3:
        return None
    x0, x1, y0, y1 = xs[0], xs[-1], ys[0], ys[-1]
    if x1 == x0 or y1 == y0:
        return None
    xn = [(x - x0) / (x1 - x0) for x in xs]
    yn = [(y - y0) / (y1 - y0) for y in ys]
    return max(range(len(xs)), key=lambda i: yn[i] - xn[i])


def elasticity(xs, ys):
    out = []
    for i in range(len(xs) - 1):
        if ys[i] <= 0 or xs[i] <= 0:
            out.append(0.0)
            continue
        out.append(((ys[i + 1] - ys[i]) / ys[i]) / (xs[i + 1] / xs[i] - 1))
    return out


# ============================================================================
# workload 生成
# ============================================================================
def gen_workload(args, prompts: int) -> list[dict]:
    kind = args.workload
    if kind == "code":
        return [{"prompt": CODE_PROMPT, "in_len": len(CODE_PROMPT),
                 "out_len": args.out_len} for _ in range(prompts)]
    if kind == "trace":
        if not args.trace or not Path(args.trace).exists():
            raise SystemExit(f"[ERR] trace 文件不存在: {args.trace}")
        rows = []
        for ln in Path(args.trace).read_text().splitlines():
            try:
                o = json.loads(ln)
            except json.JSONDecodeError:
                continue
            conv = o.get("conversations") or o.get("messages") or []
            txt = "".join(c.get("value") or c.get("content") or "" for c in conv)
            out = o.get("output_len") or o.get("max_tokens") or args.out_len
            rows.append({"prompt": txt[: args.max_in],
                         "in_len": len(txt), "out_len": int(out)})
            if len(rows) >= prompts:
                break
        if not rows:
            raise SystemExit("[ERR] trace 文件没有可用条目")
        while len(rows) < prompts:
            rows.append(dict(rows[len(rows) % len(rows)]))
        return rows[:prompts]

    pool = []
    if kind == "mix":
        for seg in args.mix.split(","):
            w, i, o = (seg.split(":") + ["", ""])[:3]
            pool.append((float(w), int(i), int(o)))
    else:
        pool = [(1.0, args.in_len, args.out_len)]

    shared = ""
    if args.prefix_frac > 0:
        shared = "".join(random.choices("abcdefghijklmnopqrstuvwxyz ",
                                        k=max(8, int(args.in_len * args.prefix_frac))))

    out = []
    total = sum(w for w, _, _ in pool)
    for _ in range(prompts):
        il, ol = pool[0][1], pool[0][2]
        r = random.random() * total
        acc = 0.0
        for w, i, o in pool:
            acc += w
            if r <= acc:
                il, ol = i, o
                break
        if kind == "random":
            il = random.randint(args.in_min, args.in_max)
            ol = random.randint(args.out_min, args.out_max)
        body = "".join(random.choices("abcdefghijklmnopqrstuvwxyz ",
                                      k=max(il - len(shared), 0)))
        prompt = shared + body
        out.append({"prompt": prompt, "in_len": len(prompt), "out_len": ol})
    return out


# ============================================================================
# 客户端（OpenAI 流式）
# ============================================================================
def _parse_sse(line: bytes):
    line = line.strip()
    if not line.startswith(b"data:"):
        return None
    data = line[5:].strip()
    if data == b"[DONE]":
        return "[DONE]"
    try:
        return json.loads(data)
    except json.JSONDecodeError:
        return None


def _iter_sse_lines(resp):
    """从 urllib 响应逐行读取 SSE 事件。"""
    while True:
        line = resp.readline()
        if not line:
            break
        yield line


def _send_one_inner(req: dict, timeout: int, stream: bool) -> dict:
    import urllib.request, urllib.error
    payload = {"model": MODEL, "messages": [{"role": "user", "content": req["prompt"]}],
               "max_tokens": req["out_len"], "temperature": 0.0, "stream": stream,
               "stream_options": {"include_usage": True}}
    body = json.dumps(payload).encode()
    rr = urllib.request.Request(f"{URL}/v1/chat/completions", data=body,
                                headers={"Content-Type": "application/json"})
    t_send = time.time()
    t_first = t_done = t_send
    toks = 0
    err = None
    inter = []
    prev = None
    try:
        with urllib.request.urlopen(rr, timeout=timeout) as resp:
            if stream:
                usage_tokens = None
                for raw in _iter_sse_lines(resp):
                    obj = _parse_sse(raw)
                    if obj is None:
                        continue
                    if obj == "[DONE]":
                        break
                    if isinstance(obj, dict) and obj.get("usage"):
                        usage_tokens = obj["usage"].get("completion_tokens")
                        continue
                    t = time.time()
                    try:
                        txt = obj["choices"][0].get("delta", {}).get("content")
                    except (KeyError, IndexError, TypeError):
                        txt = None
                    if txt:
                        if prev is None:
                            t_first = t
                        else:
                            inter.append(t - prev)
                        prev = t
                if usage_tokens is not None:
                    toks = usage_tokens
                t_done = time.time()
            else:
                obj = json.loads(resp.read())
                txt = (obj["choices"][0]["message"].get("content") or "")
                toks = obj.get("usage", {}).get("completion_tokens") or len(txt)
                t_done = time.time()
                if toks > 0:
                    t_first = t_done
    except urllib.error.HTTPError as e:
        err = f"HTTP {e.code}: {(e.read()[:120] if hasattr(e, 'read') else b'')!r}"
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:120]}"

    ttft = (t_first - t_send) * 1000
    e2e = (t_done - t_send) * 1000
    tpot = (e2e - ttft) / max(toks - 1, 1) if toks > 1 else 0.0
    itl = statistics.mean(inter) * 1000 if inter else 0.0
    return {"prompt_len": req["in_len"], "out_tokens": toks, "ttft_ms": ttft,
            "e2e_ms": e2e, "tpot_ms": tpot, "itl_ms": itl, "err": err}


def send_one_sync(req: dict, timeout: int, stream: bool) -> dict:
    _PEAK.enter()
    try:
        return _send_one_inner(req, timeout, stream)
    finally:
        _PEAK.leave()


def run_scenario(args, reqs: list[dict], concurrency: int) -> list[dict]:
    import concurrent.futures
    _PEAK.reset()
    n = len(reqs)
    stream = not args.no_stream
    if args.scenario == "single-stream":
        out = []
        for r in reqs:
            if _T_STOP:
                break
            out.append(send_one_sync(r, args.timeout, stream))
        return out
    if args.scenario == "server":
        times = []
        t = 0.0
        for _ in range(n):
            t += random.expovariate(args.rate) if args.rate > 0 else 0.0
            times.append(t)
        results = [None] * n

        def work(i):
            if i > 0:
                time.sleep(max(0.0, times[i] - times[i - 1]))
            results[i] = send_one_sync(reqs[i], args.timeout, stream)

        workers = min(args.max_conn or n, n)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(work, range(n)))
        return [r for r in results if r is not None]
    # offline / closed-loop
    workers = min(concurrency or n, n)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda r: send_one_sync(r, args.timeout, stream), reqs))


# ============================================================================
# 汇总
# ============================================================================
RUN_COLS = [
    "ts", "label", "scenario", "cfg_start", "cfg_args", "parallel", "ep", "vllm",
    "gpu_model", "ngpu", "sm", "driver", "self", "n_experts", "dspark",
    "conc", "conc_peak", "input_len", "output_len", "prompts", "rate", "seed", "run",
    "duration_s", "out_tps", "per_card_tps", "goodput", "req_ps", "failed",
    "ttft_mean", "ttft_p50", "ttft_p90", "ttft_p99", "ttft_max",
    "tpot_mean", "tpot_p50", "tpot_p99",
    "e2e_mean", "e2e_p50", "e2e_p99", "itl_mean",
    "slo_ttft", "slo_e2e", "slo_met", "drift_pct",
    "power_total_w", "tokens_per_j", "uptime_s",
]


def summarize(reqs, args, fp, duration, power, seed, run_idx):
    ttft = [r["ttft_ms"] for r in reqs if not r["err"]]
    e2e = [r["e2e_ms"] for r in reqs if not r["err"]]
    tpot = [r["tpot_ms"] for r in reqs if not r["err"]]
    itl = [r["itl_ms"] for r in reqs if r["itl_ms"] > 0]
    out_toks = sum(r["out_tokens"] for r in reqs)
    good = [r for r in reqs if not r["err"]
            and r["ttft_ms"] <= args.slo_ttft and r["e2e_ms"] <= args.slo_e2e]
    good_toks = sum(r["out_tokens"] for r in good)

    drift = 0.0
    if len(reqs) >= 20:
        by = {}
        for r in reqs:
            by.setdefault(int(r["e2e_ms"] // 1000), []).append(r["out_tokens"])
        seg = [sum(by[w]) for w in sorted(by)]
        if len(seg) >= 4:
            h1, h2 = seg[: len(seg) // 2], seg[len(seg) // 2:]
            m1 = statistics.mean(h1) if h1 else 0
            m2 = statistics.mean(h2) if h2 else 0
            if m1:
                drift = (m2 - m1) / m1 * 100

    ngpu = fp.get("ngpu_used") or fp.get("ngpu") or 4
    slo_met = len(good) / len(reqs) * 100 if reqs else 0.0
    j = power["total_w"] * duration
    return {
        "ts": now(), "label": args.label, "scenario": args.scenario,
        "cfg_start": fp["start_sh"], "cfg_args": fp["args"],
        "parallel": "|".join(fp["parallel"]), "ep": int(fp["ep"]), "vllm": fp["vllm"],
        "gpu_model": fp.get("model", ""), "ngpu": ngpu, "sm": fp.get("sm", ""),
        "driver": fp.get("driver", ""), "self": fp["self"],
        "n_experts": fp.get("n_experts", ""), "dspark": int(fp.get("dspark", False)),
        "conc": getattr(args, "conc", 0), "conc_peak": _PEAK.peak,
        "input_len": getattr(args, "in_len", 0),
        "output_len": getattr(args, "out_len", 0), "prompts": len(reqs),
        "rate": getattr(args, "rate", 0), "seed": seed, "run": run_idx,
        "duration_s": round(duration, 1),
        "out_tps": round(out_toks / duration, 2) if duration else 0.0,
        "per_card_tps": round(out_toks / duration / ngpu, 2) if duration else 0.0,
        "goodput": round(good_toks / duration, 2) if duration else 0.0,
        "req_ps": round(len(reqs) / duration, 3) if duration else 0.0,
        "failed": sum(1 for r in reqs if r["err"]),
        "ttft_mean": round(statistics.mean(ttft), 1) if ttft else 0.0,
        "ttft_p50": round(percentile(ttft, .5), 1), "ttft_p90": round(percentile(ttft, .9), 1),
        "ttft_p99": round(percentile(ttft, .99), 1), "ttft_max": round(max(ttft), 1) if ttft else 0.0,
        "tpot_mean": round(statistics.mean(tpot), 2) if tpot else 0.0,
        "tpot_p50": round(percentile(tpot, .5), 2), "tpot_p99": round(percentile(tpot, .99), 2),
        "e2e_mean": round(statistics.mean(e2e), 1) if e2e else 0.0,
        "e2e_p50": round(percentile(e2e, .5), 1), "e2e_p99": round(percentile(e2e, .99), 1),
        "itl_mean": round(statistics.mean(itl), 2) if itl else 0.0,
        "slo_ttft": args.slo_ttft, "slo_e2e": args.slo_e2e, "slo_met": round(slo_met, 1),
        "drift_pct": round(drift, 1),
        "power_total_w": round(power["total_w"], 1),
        "tokens_per_j": round(out_toks / j, 2) if j else 0.0,
        "uptime_s": service_uptime(),
    }


def append_row(path, cols, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def read_rows(path):
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def done_keys(path):
    return {(r["label"], int(float(r["conc"])), int(r["run"]), r["scenario"])
            for r in read_rows(path)}


# ============================================================================
# run
# ============================================================================
def cmd_run(args) -> int:
    lock = lock_or_die()
    install_sigint()
    fp = config_fp()
    if not service_ok():
        say(f"[ERR] 服务未响应 {URL}")
        return 1
    try:
        if shutil.disk_usage(OUT).free / KB ** 3 < 2:
            say("[ERR] 磁盘剩余 < 2 GB")
            return 1
    except OSError:
        pass

    deadline = time.time() + args.max_hours * 3600 if args.max_hours else 0
    done = done_keys(RUNS_CSV) if args.resume else set()

    say(f"\n{'=' * 70}")
    say(f" label={args.label}  scenario={args.scenario}  workload={args.workload}")
    say(f" 硬件 {fp.get('model','?')} × {fp.get('ngpu_used') or fp.get('ngpu',0)} 张在用"
        f"（整机 {fp.get('ngpu',0)}）  sm_{fp.get('sm','?')}  "
        f"驱动 {fp.get('driver','?')}")
    say(f" 模型 {MODEL}  experts={fp.get('n_experts','?')}  "
        f"DSpark={fp.get('dspark',False)}  并行 {','.join(fp['parallel']) or '-'}"
        f"  EP={fp['ep']}")
    say(f" SLO: TTFT<{args.slo_ttft}ms  E2E<{args.slo_e2e}ms")
    say(f" 配置指纹 {fp['start_sh']}/{fp['args']}  脚本 {fp['self']}")
    say(f"{'=' * 70}")

    concs, prompts = [args.conc], [args.prompts]
    if args.band:
        concs, prompts = [], []
        for b in args.band:
            p, cs = b.split(":", 1)
            for c in cs.replace(",", " ").split():
                concs.append(int(c))
                prompts.append(int(p))

    total = 0
    for conc, n_p in zip(concs, prompts):
        for r_i in range(1, args.repeat + 1):
            if _T_STOP or (deadline and time.time() >= deadline):
                say("[预算/中断] 停止")
                break
            if args.resume and (args.label, conc, r_i, args.scenario) in done:
                say(f"  conc={conc} run={r_i} 已完成，跳过")
                continue
            seed = 0 if args.fixed_seed else random.randrange(10 ** 6)
            random.seed(seed)
            reqs = gen_workload(args, n_p)

            power = PowerSampler(indices=",".join(fp.get("devices") or []))
            power.start()
            t0 = time.time()
            say(f"  conc={conc} prompts={len(reqs)} run={r_i}/{args.repeat} seed={seed} ...",
                end="", flush=True)
            try:
                results = run_scenario(args, reqs, conc)
            except Exception as e:
                say(f" FAIL {type(e).__name__}: {str(e)[:100]}")
                power.stop()
                continue
            dur = time.time() - t0
            pstat = power.stop()
            row = summarize(results, args, fp, dur, pstat, seed, r_i)
            append_row(RUNS_CSV, RUN_COLS, row)
            say(f" {row['out_tps']:.1f} tok/s  goodput {row['goodput']:.1f}  "
                f"TTFT p99 {row['ttft_p99']:.0f}ms  SLO {row['slo_met']:.0f}%  "
                f"并发实测 {row['conc_peak']}/{conc}  {row['tokens_per_j']:.2f} tok/J")
            if row["conc_peak"] > conc:
                say(f"    ⚠ 实测并发 {row['conc_peak']} 超过设定 {conc}，客户端有问题")
            if abs(row["drift_pct"]) > 20:
                say(f"    ⚠ 非稳态：吞吐随时间漂移 {row['drift_pct']:.0f}%，"
                    f"该配置可能已进入排队区")
            total += 1
            time.sleep(args.cooldown)

    say(f"\n完成 {total} 次运行")
    if not args.skip_qa:
        time.sleep(args.qa_delay)
        do_qa(args.label, fp)
    subprocess.run([sys.executable, __file__, "analyze", "--label", args.label])
    return 0


# ============================================================================
# 质量
# ============================================================================
Q_PROMPTS = [
    ("arith1", "1+1 等于几？只回答数字。", "2"),
    ("reverse", "把 hello world 反过来写。", "dlrow olleh"),
    ("series", "数列 2,4,8,16 的下一个数是多少？只回答数字。", "32"),
    ("capital", "中国的首都是哪里？只回答城市名。", "北京"),
    ("extract", "从“张三,25,北京”中提取年龄，只回答数字。", "25"),
    ("code", "写一个 Python 函数 add(a,b) 返回两数之和。", "def"),
    ("json", "原样输出这段 JSON：{\"name\":\"test\",\"n\":3}", "test"),
    ("explain", "用一句话解释什么是 GPU。", ""),
    ("sort", "列举三种排序算法的名字。", ""),
    ("trans", "把“今天天气很好”翻译成英文。", ""),
]


def chat_sync(prompt, max_tokens=128, timeout=180):
    import urllib.request
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(f"{URL}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    text = (d["choices"][0]["message"].get("content") or "").strip()
    return text, (time.time() - t0) * 1000, int(d.get("usage", {}).get("completion_tokens") or 0)


def repeat_ratio(s):
    if len(s) < 20:
        return 0.0
    best = 0
    for k in range(8, min(40, len(s) // 2) + 1):
        for i in range(0, len(s) - k + 1):
            c = s.count(s[i:i + k])
            if c >= 3:
                best = max(best, k * c)
                break
    return round(best / len(s), 2)


QA_COLS = ["ts", "label", "cfg_start", "vllm", "prompt_id", "tokens",
           "latency_ms", "sha1", "repeat_ratio", "passed", "head"]


def do_qa(label, fp):
    say(f"\n---- 质量抽检 [{label}] ----")
    say(f"{'id':>9} {'tok':>5} {'ms':>7} {'重复':>5} {'结果':>5}  片段")
    say("-" * 76)
    npass = 0
    for pid, prompt, must in Q_PROMPTS:
        try:
            text, ms, toks = chat_sync(prompt)
        except Exception as e:
            say(f"{pid:>9}  [ERR] {type(e).__name__}: {str(e)[:50]}")
            append_row(QA_CSV, QA_COLS, {"ts": now(), "label": label, "cfg_start": fp["start_sh"],
                                         "vllm": fp["vllm"], "prompt_id": pid, "tokens": 0,
                                         "latency_ms": 0, "sha1": "", "repeat_ratio": 0.0,
                                         "passed": 0, "head": f"ERROR {type(e).__name__}"})
            continue
        sha = hashlib.sha1(text.encode()).hexdigest()[:10]
        rr = repeat_ratio(text)
        ok = 1 if (must == "" or must.lower() in text.lower()) else 0
        if rr > 0.5:
            ok = 0
        npass += ok
        append_row(QA_CSV, QA_COLS, {"ts": now(), "label": label, "cfg_start": fp["start_sh"],
                                     "vllm": fp["vllm"], "prompt_id": pid, "tokens": toks,
                                     "latency_ms": round(ms), "sha1": sha, "repeat_ratio": rr,
                                     "passed": ok, "head": text[:40].replace("\n", " ")})
        say(f"{pid:>9} {toks:>5} {ms:>7.0f} {rr:>5.2f} {'✓' if ok else '✗':>5}  {text[:34]!r}")

    shas = []
    for _ in range(3):
        try:
            t, _, _ = chat_sync("请输出数字 7，只输出数字。", 8)
            shas.append(hashlib.sha1(t.encode()).hexdigest()[:10])
        except Exception:
            shas.append("ERR")
    det = 1 if len(set(shas)) == 1 else 0
    append_row(QA_CSV, QA_COLS, {"ts": now(), "label": label, "cfg_start": fp["start_sh"],
                                 "vllm": fp["vllm"], "prompt_id": "__determinism__", "tokens": 0,
                                 "latency_ms": 0, "sha1": "|".join(shas), "repeat_ratio": 0.0,
                                 "passed": det, "head": ""})
    say(f"\n通过 {npass}/{len(Q_PROMPTS)}   确定性 {'✔' if det else '✘'}")
    return npass


# ============================================================================
# analyze / compare / report / pack
# ============================================================================
def fnum(r, k):
    try:
        return float(r.get(k) or 0)
    except (TypeError, ValueError):
        return 0.0


def cmd_analyze(args):
    rows = read_rows(RUNS_CSV)
    if not rows:
        say("没有数据")
        return 1
    label = args.label or sorted({r["label"] for r in rows})[-1]
    g = {}
    for r in rows:
        if r["label"] == label:
            g.setdefault(int(fnum(r, "conc")), []).append(r)
    if not g:
        say(f"标签 {label} 无数据")
        return 1
    concs = sorted(g)
    say(f"\n===== 分析 [{label}]  档位 {len(concs)} =====")
    hdr = (f"{'并发':>5} {'实测':>5} {'n':>3} {'TPS':>8} {'每卡':>7} {'goodput':>8} "
           f"{'CI95':>7} {'CV%':>5} {'TTFTp99':>8}")
    say(hdr)
    say("-" * len(hdr))
    med = {}
    for c in concs:
        rs = g[c]
        st = stats([fnum(r, "out_tps") for r in rs])
        med[c] = st["med"]
        pc = statistics.median([fnum(r, "per_card_tps") for r in rs])
        gp = statistics.median([fnum(r, "goodput") for r in rs])
        tt = statistics.median([fnum(r, "ttft_p99") for r in rs])
        dr = statistics.median([fnum(r, "drift_pct") for r in rs])
        pk = int(statistics.median([fnum(r, "conc_peak") for r in rs]) or 0)
        say(f"{c:>5} {pk:>5} {st['n']:>3} {st['med']:>8.1f} {pc:>7.0f} {gp:>8.1f} "
            f"±{st['ci']:>6.1f} {st['cv']:>5.1f} {tt:>8.0f}")

    xs, ys = concs, [med[c] for c in concs]
    say("\n-- 边际与显著性 --")
    for i in range(len(xs) - 1):
        a, b = xs[i], xs[i + 1]
        sa = stats([fnum(r, "out_tps") for r in g[a]])
        sb = stats([fnum(r, "out_tps") for r in g[b]])
        d = sb["med"] - sa["med"]
        e = ((sb["med"] - sa["med"]) / sa["med"]) / (b / a - 1) if sa["med"] else 0
        sig = "✗ 无显著差异" if abs(d) < sa["ci"] + sb["ci"] else ("✓ 显著上升" if d > 0 else "✓ 显著下降")
        say(f"{a:>5}→{b:<6} {d:>+8.1f}  CI和 {sa['ci']+sb['ci']:>7.1f}  弹性 {e:>6.3f}  {sig}")

    k = kneedle([math.log2(c) for c in xs], ys)
    if k is not None:
        say(f"\n拐点（Kneedle）= C {xs[k]}，吞吐 {ys[k]:.0f}")
    peak = max(ys)
    pc = xs[ys.index(peak)]
    ngpu = int(fnum(g[pc][0], "ngpu") or 1)
    say(f"峰值 {peak:.0f} tok/s @ C={pc}（每卡 {peak/ngpu:.0f}）")
    for slo in (1000, 2000, 5000):
        cap = None
        for c in concs:
            if statistics.median([fnum(r, "ttft_p99") for r in g[c]]) <= slo:
                cap = c
        say(f"SLO TTFT-P99 < {slo} ms → 可用容量 C={cap}")
    return 0


def cmd_compare(args):
    rows = read_rows(RUNS_CSV)
    ga, gb = {}, {}
    for r in rows:
        if r["label"] == args.a:
            ga.setdefault(int(fnum(r, "conc")), []).append(r)
        elif r["label"] == args.b:
            gb.setdefault(int(fnum(r, "conc")), []).append(r)
    if not ga or not gb:
        say("[ERR] 标签缺失")
        return 1
    fa = next((r for r in rows if r["label"] == args.a), {})
    fb = next((r for r in rows if r["label"] == args.b), {})
    say(f"\n===== 对比 A={args.a} B={args.b} =====")
    same = fa.get("cfg_start") == fb.get("cfg_start")
    say("配置指纹 " + ("相同 ⚠" if same else f"A={fa.get('cfg_start')} B={fb.get('cfg_start')} ✅"))
    say(f"{'并发':>5} {'A_TPS':>8} {'B_TPS':>8} {'Δ%':>7} {'A_TTFT':>7} {'B_TTFT':>7} "
        f"{'Δ%':>7} {'A_TPOT':>7} {'B_TPOT':>7} {'Δ%':>7} {'A_gt':>6} {'B_gt':>6}")
    say("-" * 84)
    for c in sorted(set(ga) & set(gb)):
        a, b = ga[c], gb[c]
        at = statistics.median([fnum(r, "out_tps") for r in a])
        bt = statistics.median([fnum(r, "out_tps") for r in b])
        att = statistics.median([fnum(r, "ttft_mean") for r in a])
        btt = statistics.median([fnum(r, "ttft_mean") for r in b])
        atp = statistics.median([fnum(r, "tpot_mean") for r in a])
        btp = statistics.median([fnum(r, "tpot_mean") for r in b])
        agp = statistics.median([fnum(r, "goodput") for r in a])
        bgp = statistics.median([fnum(r, "goodput") for r in b])
        say(f"{c:>5} {at:>8.1f} {bt:>8.1f} {(bt/at-1)*100:>+6.1f}% "
            f"{att:>7.0f} {btt:>7.0f} {(btt/att-1)*100 if att else 0:>+6.1f}% "
            f"{atp:>7.1f} {btp:>7.1f} {(btp/atp-1)*100 if atp else 0:>+6.1f}% "
            f"{agp:>6.1f} {bgp:>6.1f}")
    return 0


def cmd_report(args):
    rows = read_rows(RUNS_CSV)
    md = [f"# 推理性能测试报告", "", f"- 生成：{now()}", f"- 模型：{MODEL}", f"- 服务：{URL}"]
    for label in args.labels:
        g = {}
        for r in rows:
            if r["label"] == label:
                g.setdefault(int(fnum(r, "conc")), []).append(r)
        if not g:
            continue
        md += ["", f"## {label}", "",
               "| 并发 | 样本 | 吞吐 | 每卡 | goodput | CV% | TTFT p99 | TPOT | E2E p99 | SLO% |",
               "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for c in sorted(g):
            rs = g[c]
            st = stats([fnum(r, "out_tps") for r in rs])
            md.append(f"| {c} | {st['n']} | {st['med']:.1f} | "
                      f"{statistics.median([fnum(r,'per_card_tps') for r in rs]):.0f} | "
                      f"{statistics.median([fnum(r,'goodput') for r in rs]):.1f} | "
                      f"{st['cv']:.1f} | "
                      f"{statistics.median([fnum(r,'ttft_p99') for r in rs]):.0f} | "
                      f"{statistics.median([fnum(r,'tpot_mean') for r in rs]):.1f} | "
                      f"{statistics.median([fnum(r,'e2e_p99') for r in rs])/1000:.1f}s | "
                      f"{statistics.median([fnum(r,'slo_met') for r in rs]):.0f} |")
        md.append("")
    out = OUT / f"report-{now().replace(' ','_').replace(':','')}.md"
    out.write_text("\n".join(md))
    say(f"已生成 {out}")
    return 0


def cmd_pack(args):
    tgz = Path.home() / f"bench-{datetime.now().strftime('%m%d-%H%M')}.tar.gz"
    subprocess.run(["tar", "czf", str(tgz), "-C", str(PROJ / "task1" / "outputs"), "bench"],
                   check=True)
    say(f"打包完成：{tgz} ({tgz.stat().st_size/KB/KB:.1f} MB)")
    return 0


# ============================================================================
# selftest（含 mock 服务器端到端）
# ============================================================================
def cmd_selftest(args):
    ok = [True]

    def check(name, cond, detail=""):
        say(f"  {'✅' if cond else '❌'} {name}{('  ' + detail) if detail else ''}")
        if not cond:
            ok[0] = False

    say("===== 离线自检 =====")
    st = stats([100, 102, 98, 101, 99])
    check("中位数", abs(st["med"] - 100) < 1e-9)
    check("CV 合理", 1.0 < st["cv"] < 2.0, f"{st['cv']:.2f}%")
    check("CI95", st["ci"] > 0)
    check("单样本无 CI", stats([5])["ci"] == 0.0)
    check("空输入", stats([])["n"] == 0)
    check("MAD 离群", stats([100, 100, 100, 100, 1000])["outliers"] >= 1)
    check("分位数", abs(percentile([1, 2, 3, 4], 0.5) - 2.5) < 1e-9)
    check("Kneedle", kneedle([math.log2(x) for x in [1, 2, 4, 8, 16, 32]],
                             [100, 190, 340, 520, 640, 680]) is not None)
    check("线性弹性=1", abs(elasticity([1, 2], [100, 200])[0] - 1) < 1e-9)
    check("退化重复检出", repeat_ratio("啊" * 60) > 0.8)
    check("正常文本不误报", repeat_ratio("先测量再归因最后对照实验验证收益。") < 0.2)

    say("\n===== workload 自检 =====")
    ns = argparse.Namespace(workload="random", in_min=100, in_max=200, out_min=20, out_max=50,
                            in_len=0, out_len=0, mix="", prefix_frac=0, trace="", max_in=10 ** 6)
    wl = gen_workload(ns, 50)
    check("random 生成", len(wl) == 50 and all(100 <= x["in_len"] <= 200 for x in wl))
    ns2 = argparse.Namespace(workload="prefix", in_min=0, in_max=0, out_min=0, out_max=0,
                             in_len=512, out_len=128, mix="", prefix_frac=0.5, trace="",
                             max_in=10 ** 6)
    wl2 = gen_workload(ns2, 10)
    check("prefix 共享", all(x["prompt"].startswith(wl2[0]["prompt"][:200]) for x in wl2))

    say("\n===== mock 服务器端到端 =====")
    try:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import socket, threading

        class MockHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                ln = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(ln) or b"{}")
                n = body.get("max_tokens", 16)
                stream = body.get("stream", False)
                self.send_response(200)
                if stream:
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for i in range(n):
                        chunk = {"choices": [{"delta": {"content": "x"},
                                              "index": 0, "finish_reason": None}]}
                        self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                        self.wfile.flush()
                        time.sleep(0.003)
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(
                        {"choices": [{"message": {"content": "x" * n}}],
                         "usage": {"completion_tokens": n}}).encode())

            def log_message(self, *a):
                pass

        with socket.socket() as s0:
            s0.bind(("127.0.0.1", 0))
            port = s0.getsockname()[1]
        srv = HTTPServer(("127.0.0.1", port), MockHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        time.sleep(0.8)

        global URL
        URL = f"http://127.0.0.1:{port}"
        ns3 = argparse.Namespace(timeout=30, no_stream=False, scenario="offline", max_conn=64)
        # 先发一个预热请求，消除服务端线程冷启动
        run_scenario(ns3, [{"prompt": "warm", "in_len": 2, "out_len": 4}], 1)
        reqs = [{"prompt": "hi", "in_len": 2, "out_len": 16} for _ in range(8)]
        res = run_scenario(ns3, reqs, 8)
        check("端到端完成", len(res) == 8 and all(r["out_tokens"] == 16 for r in res))
        check("TTFT 合理", all(0 < r["ttft_ms"] < 5000 for r in res), f"{res[0]['ttft_ms']:.1f}ms")
        check("ITL 非零", all(r["itl_ms"] > 0 for r in res), f"{res[0]['itl_ms']:.3f}ms")
        check("实测并发 = 设定并发", _PEAK.peak == 8, f"peak={_PEAK.peak}")
        srv.shutdown()
    except Exception as e:
        check("mock 端到端", False, f"{type(e).__name__}: {str(e)[:120]}")

    say(f"\n{'全部通过 ✅' if ok[0] else '有失败 ❌'}")
    return 0 if ok[0] else 1


# ============================================================================
# CLI
# ============================================================================
def main():
    ap = argparse.ArgumentParser(description="后端无关的 LLM 推理评测 + 质量回归 (v7)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("label")
    r.add_argument("--scenario", default="closed-loop",
                   choices=["single-stream", "closed-loop", "offline", "server"])
    r.add_argument("--conc", type=int, default=8)
    r.add_argument("--band", nargs="+", help='例如 "600:8,16,32" 按请求数分组的多并发')
    r.add_argument("--rate", type=float, default=0, help="server 场景目标 QPS")
    r.add_argument("--prompts", type=int, default=200)
    r.add_argument("--repeat", type=int, default=8)
    r.add_argument("--workload", default="fixed",
                   choices=["fixed", "random", "mix", "prefix", "trace", "code"])
    r.add_argument("--in-len", type=int, default=1024)
    r.add_argument("--out-len", type=int, default=512)
    r.add_argument("--in-min", type=int, default=128)
    r.add_argument("--in-max", type=int, default=2048)
    r.add_argument("--out-min", type=int, default=32)
    r.add_argument("--out-max", type=int, default=512)
    r.add_argument("--mix", default="1.0:1024:512")
    r.add_argument("--prefix-frac", type=float, default=0.0)
    r.add_argument("--trace", help="JSONL 回放文件")
    r.add_argument("--max-in", type=int, default=10 ** 6)
    r.add_argument("--slo-ttft", type=float, default=2000)
    r.add_argument("--slo-e2e", type=float, default=30000)
    r.add_argument("--no-stream", action="store_true")
    r.add_argument("--max-conn", type=int, default=0)
    r.add_argument("--cooldown", type=float, default=10)
    r.add_argument("--max-hours", type=float, default=0)
    r.add_argument("--timeout", type=int, default=3600)
    r.add_argument("--resume", action="store_true", default=True)
    r.add_argument("--no-resume", dest="resume", action="store_false")
    r.add_argument("--skip-qa", action="store_true")
    r.add_argument("--qa-delay", type=int, default=15)
    r.add_argument("--fixed-seed", action="store_true")
    r.set_defaults(func=cmd_run)

    a = sub.add_parser("analyze")
    a.add_argument("--label")
    a.set_defaults(func=cmd_analyze)

    c = sub.add_parser("compare")
    c.add_argument("a"); c.add_argument("b")
    c.set_defaults(func=cmd_compare)

    rp = sub.add_parser("report")
    rp.add_argument("labels", nargs="+")
    rp.set_defaults(func=cmd_report)

    pk = sub.add_parser("pack")
    pk.set_defaults(func=cmd_pack)

    qa = sub.add_parser("qa")
    qa.add_argument("label")
    qa.set_defaults(func=lambda a: (do_qa(a.label, config_fp()), 0)[1])

    st = sub.add_parser("selftest")
    st.set_defaults(func=cmd_selftest)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
