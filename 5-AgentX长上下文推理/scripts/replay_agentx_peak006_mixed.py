#!/usr/bin/env python3
"""Replay the AgentX peak mixed trace workload with per-request timings."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time
from urllib.request import Request, urlopen
import uuid

from screen_qnorm_long_history import NOTE

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "results/candidate-006-indexer-call-cap256-workload-router-expandable-cumem-20261120T233254Z-2431fe75b51b/direct-transport-v2/c64-final-requests.jsonl"
MODEL = "deepseek-v4-flash"
RANKS = range(4)
METRICS_RE = re.compile(
    r'^vllm:(num_requests_running|num_requests_waiting|generation_tokens_total|'
    r'prompt_tokens_total|prefix_cache_hits_total)\{([^}]+)\}\s+(\S+)'
)
RANK_RE = re.compile(r'engine="([0-3])"')


def json_write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def lengths():
    with LEDGER.open() as ledger:
        rows = [r for r in map(json.loads, ledger) if r.get("measured") and r.get("out_tokens", 0)]
    warm = [r for r in rows if r["cached_tokens"] > .8 * r["in_tokens"] and r["out_tokens"] >= 512]
    cold = [r["in_tokens"] for r in rows if r["cached_tokens"] < .5 * r["in_tokens"]]
    warm_q = {
        key: [int(n) for n in statistics.quantiles([r[key] for r in warm], n=4)]
        for key in ("cached_tokens", "out_tokens")
    }
    cold_q = [int(n) for n in statistics.quantiles(cold, n=10)]
    return warm_q, [cold_q[i] for i in (4, 6, 7, 8)]


class Replay:
    def __init__(self, args):
        self.args = args
        self.service = args.service.rstrip("/")
        self.unit = f"task4-model-{args.service_run}.service"
        self.launch = ROOT / "results" / args.service_run / "launch.json"
        self.out = args.output.resolve()
        self.nonce = uuid.uuid4().hex
        self.lock = threading.Lock()

    def service_pid(self):
        launch = json.loads(self.launch.read_text())
        if launch["id"] != self.args.service_run or launch["gpu_ids"] != [4, 5, 6, 7]:
            raise RuntimeError(f"Unexpected service identity in {self.launch}")
        pid = launch["pid"]
        cgroup = subprocess.check_output(
            ["systemctl", "--user", "show", "-p", "ControlGroup", "--value", self.unit],
            text=True,
        ).strip()
        pid_cgroups = Path(f"/proc/{pid}/cgroup").read_text().splitlines()
        if not cgroup or not any(row.split(":", 2)[-1] == cgroup for row in pid_cgroups):
            raise RuntimeError(f"Service PID {pid} does not belong to {self.unit}")
        return pid

    def http(self, path, data=None, *, rank=None, timeout=10):
        headers = {"Content-Type": "application/json"}
        if rank is not None:
            headers["X-data-parallel-rank"] = str(rank)
        return urlopen(Request(
            self.service + path, data=json.dumps(data).encode() if data is not None else None,
            headers=headers,
        ), timeout=timeout)

    def record(self, name, data):
        with self.lock, (self.out / name).open("a") as stream:
            stream.write(json.dumps(data) + "\n")

    def snapshot(self, phase):
        values = {}
        with self.http("/metrics") as stream:
            for line in stream:
                match = METRICS_RE.match(line.decode())
                if match:
                    metric, tags, value = match.groups()
                    rank = RANK_RE.search(tags)
                    if rank:
                        values.setdefault(metric, {})[int(rank[1])] = float(value)
        self.record("samples.jsonl", {"phase": phase, "unix": time.time(), "metrics": values})
        return values

    def request(self, phase, lane, prompt, output):
        rank = lane % 4
        body = {
            "model": MODEL, "prompt": prompt, "max_tokens": output, "temperature": 0,
            "ignore_eos": True, "add_special_tokens": False, "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": False},
            "return_token_ids": self.args.token_ids, "cache_salt": f"{self.nonce}-{lane}",
        }
        record = {
            "phase": phase, "lane": lane, "rank": rank, "input_requested": len(prompt),
            "output_requested": output, "started_unix": time.time(), "ok": False,
            "ttft_s": None, "usage": None,
        }
        started = time.monotonic()
        record["started_monotonic"] = started
        done = False
        finish_reason = None
        emitted = 0
        digest = hashlib.sha256()
        output_ids = [] if getattr(self.args, "record_output_token_ids", False) else None
        try:
            with self.http("/v1/completions", body, rank=rank, timeout=420) as stream:
                for raw in stream:
                    if not raw.startswith(b"data:"):
                        continue
                    payload = raw[5:].strip()
                    if payload == b"[DONE]":
                        done = True
                        break
                    event = json.loads(payload)
                    if event.get("error"):
                        raise RuntimeError("Server emitted an SSE error")
                    for choice in event.get("choices", []):
                        token_ids = choice.get("token_ids") or []
                        if token_ids:
                            emitted += len(token_ids)
                            if output_ids is not None:
                                output_ids.extend(token_ids)
                            digest.update(b"".join(token.to_bytes(4, "little") for token in token_ids))
                        if record["ttft_s"] is None and (token_ids or choice.get("text")):
                            record["ttft_s"] = time.monotonic() - started
                        if choice.get("finish_reason") is not None:
                            finish_reason = choice["finish_reason"]
                    if event.get("usage") is not None:
                        record["usage"] = event["usage"]
            usage = record["usage"] or {}
            if not (done and finish_reason == "length" and record["ttft_s"] is not None
                    and usage.get("completion_tokens") == output
                    and usage.get("prompt_tokens") == len(prompt)
                    and (not self.args.token_ids or emitted == output)):
                raise RuntimeError("Unexpected stream termination or token counts")
            details = usage.get("prompt_tokens_details") or {}
            if details.get("cached_tokens") is None:
                raise RuntimeError("Missing prompt cache usage")
            record["ok"] = True
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        record["finished_monotonic"] = time.monotonic()
        record["elapsed_s"] = record["finished_monotonic"] - started
        if self.args.token_ids:
            record["emitted_token_ids"] = emitted
            record["output_ids_sha256"] = digest.hexdigest()
        if output_ids is not None:
            record["output_token_ids"] = output_ids
        record["sse_done"] = done
        record["finish_reason"] = finish_reason
        self.record("requests.jsonl", record)
        return record

    def smoke(self):
        with self.http("/tokenize", {"model": MODEL, "prompt": NOTE, "add_special_tokens": False}) as response:
            tokens = json.load(response)["tokens"]
        row = self.request("smoke", 0, tokens, 8)
        print(json.dumps(row), flush=True)
        return row["ok"]

    def wait_for_decode(self, before):
        deadline = time.monotonic() + 55
        old = before.get("generation_tokens_total", {})
        while time.monotonic() < deadline:
            current = self.snapshot("warm").get("generation_tokens_total", {})
            if len(current) == 4 and all(current[i] - old.get(i, 0) >= 8 for i in RANKS):
                return time.monotonic()
            time.sleep(0.25)
        raise RuntimeError("Decode did not start on all four ranks")

    def profile(self):
        label = f"local-mixed-c64-{self.nonce}"
        with self.http("/start_profile", {
            "profile_prefix": label, "delay_iterations": 0, "max_iterations": 8,
        }, timeout=120):
            pass
        try:
            deadline = time.monotonic() + 100
            previous = {}
            while time.monotonic() < deadline:
                files = {
                    p.name: p.stat().st_size
                    for p in self.args.trace_dir.glob(label + "_dp*.pt.trace.json.gz")
                }
                if len(files) == 4 and files == previous and all(files.values()):
                    return files
                previous = files
                time.sleep(3)
            raise RuntimeError(f"Incomplete profiler capture: {files}")
        finally:
            with self.http("/stop_profile", {}, timeout=120):
                pass

    def run(self, pid):
        warm_q, cold_sizes = lengths()
        warm_sizes = [warm_q["cached_tokens"][i % 3] // 256 * 256 for i in range(32)]
        with self.http("/tokenize", {
            "model": MODEL, "prompt": NOTE * 3000, "add_special_tokens": False,
        }, timeout=30) as response:
            pool = json.load(response)["tokens"]
        if len(pool) < max(warm_sizes + cold_sizes) + 8192:
            raise RuntimeError("Tokenized input template is too short")
        prefixes = [pool[i * 7:i * 7 + size] for i, size in enumerate(warm_sizes)]
        json_write(self.out / "manifest.json", {
            "utc": datetime.now(timezone.utc).isoformat(), "service_run": self.args.service_run,
            "service_pid": pid, "service_url": self.service,
            "classification": "AgentX C64 local mixed replay",
            "seed_ledger": str(LEDGER), "prompt_token_pool_sha256": hashlib.sha256(
                json.dumps(pool, separators=(",", ":")).encode()
            ).hexdigest(),
            "cache_salt_nonce": self.nonce, "rank_policy": "lane % 4",
            "warm_history_tokens": warm_sizes, "cold_input_tokens_quantiles": cold_sizes,
            "warm_output_tokens_quartiles": warm_q["out_tokens"], "warm_output_token_cap": 1536,
            "cold_output_tokens": 384, "warm_suffix_tokens": 1024,
            "ttft_basis": "first output token ID" if self.args.token_ids else "first nonempty text chunk",
            "profiled": self.args.trace_dir is not None,
            "trace_dir": str(self.args.trace_dir) if self.args.trace_dir else None,
        })
        files = {}
        with ThreadPoolExecutor(max_workers=64) as executor:
            primes = [
                executor.submit(self.request, "prime", i, prefix, 1)
                for i, prefix in enumerate(prefixes)
            ]
            prime_rows = [future.result() for future in primes]
            if not all(row["ok"] for row in prime_rows):
                raise RuntimeError("Priming failed; see requests.jsonl")
            before = self.snapshot("primed")
            print("32 long prefixes primed", flush=True)
            work_started = time.monotonic()
            mixed = [
                executor.submit(
                    self.request, "warm", i, prefix + pool[-1024:],
                    min(1536, warm_q["out_tokens"][i % 3]),
                )
                for i, prefix in enumerate(prefixes)
            ]
            cold_started = self.wait_for_decode(before)
            for j in range(32):
                size = cold_sizes[(j // 4) % len(cold_sizes)]
                mixed.append(executor.submit(
                    self.request, "cold", j + 32, pool[j * 13:j * 13 + size], 384
                ))
            self.snapshot("mixed")
            print(f"32 cold inputs submitted at {cold_started - work_started:.2f}s", flush=True)
            if self.args.trace_dir:
                files = self.profile()
            rows = [future.result() for future in mixed]
        after = self.snapshot("end")
        ensure_idle(after)
        if self.service_pid() != pid:
            raise RuntimeError("Service PID changed during replay")
        phases = {phase: summarize([r for r in rows if r["phase"] == phase]) for phase in ("warm", "cold")}
        elapsed = max(row["finished_monotonic"] for row in rows) - work_started
        summary = {
            **summarize(rows), "phases": phases, "elapsed_s": elapsed,
            "output_tokens_per_s": sum(p["output_tokens"] for p in phases.values()) / elapsed,
            "cold_submission_offset_s": cold_started - work_started,
            "prime_elapsed_s": max(r["finished_monotonic"] for r in prime_rows) -
            min(r["started_monotonic"] for r in prime_rows),
            "aggregate_metric_deltas": {
                name: {rank: number - before.get(name, {}).get(rank, 0) for rank, number in ranks.items()}
                for name, ranks in after.items() if name.endswith("_total")
            },
            "traces": files,
        }
        json_write(self.out / "summary.json", summary)
        print(json.dumps(summary), flush=True)
        return summary["failures"] == 0


def ensure_idle(metrics):
    for name in ("num_requests_running", "num_requests_waiting"):
        if set(metrics.get(name, {})) != set(RANKS) or any(metrics[name].values()):
            raise RuntimeError(f"Four idle schedulers required; {name}={metrics.get(name)}")


def percentile95(values):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[(95 * len(ordered) + 99) // 100 - 1]


def summarize(rows):
    valid = [row for row in rows if row["ok"]]
    counts = Counter(row["rank"] for row in valid)
    prompt_tokens = sum(row["usage"]["prompt_tokens"] for row in valid)
    cached_tokens = sum(row["usage"]["prompt_tokens_details"]["cached_tokens"] for row in valid)
    return {
        "requests": len(rows), "successful": len(valid), "failures": len(rows) - len(valid),
        "successful_by_rank": dict(counts), "input_tokens": prompt_tokens, "cached_tokens": cached_tokens,
        "cache_hit_rate": cached_tokens / prompt_tokens if prompt_tokens else None,
        "output_tokens": sum(row["usage"]["completion_tokens"] for row in valid),
        "ttft_p95_s": percentile95([row["ttft_s"] for row in valid]),
        "request_elapsed_p95_s": percentile95([row["elapsed_s"] for row in valid]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-run", required=True, help="Task4 model service run ID")
    parser.add_argument("--output", required=True, type=Path, help="Fresh Task4 results directory")
    parser.add_argument("--service", default="http://127.0.0.1:8001")
    parser.add_argument("--trace-dir", type=Path, help="Server profiler directory. Defaults to no profiling.")
    parser.add_argument("--smoke", action="store_true", help="Check SSE and usage on one request")
    parser.add_argument("--token-ids", action="store_true", help="Verify output token IDs and hash them")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.service_run):
        parser.error("Invalid Task4 service run ID")
    replay = Replay(args)
    if not replay.out.is_relative_to(ROOT / "results"):
        parser.error("--output must be under Task4 results")
    if args.trace_dir:
        args.trace_dir = args.trace_dir.resolve()
        if not args.trace_dir.is_relative_to(ROOT / "results") or not args.trace_dir.is_dir():
            parser.error("--trace-dir must be an existing Task4 results directory")
    pid = replay.service_pid()
    replay.out.mkdir(parents=True, exist_ok=False)
    ensure_idle(replay.snapshot("start"))
    passed = replay.smoke() if args.smoke else replay.run(pid)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
