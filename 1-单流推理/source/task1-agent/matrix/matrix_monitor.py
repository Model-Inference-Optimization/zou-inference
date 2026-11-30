"""Read-only service and GPU observations for matrix_run.

Importing this module performs no I/O. Missing observations stay unavailable;
they are never converted to zero. No service, cache, or device is modified.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import subprocess
import threading
import time
import urllib.request


COUNTERS = {
    "prefix_hits": ("vllm:prefix_cache_hits_total",),
    "prefix_queries": ("vllm:prefix_cache_queries_total",),
    "accepted_tokens": ("vllm:spec_decode_num_accepted_tokens_total",),
    "draft_tokens": ("vllm:spec_decode_num_draft_tokens_total",),
    "drafts": ("vllm:spec_decode_num_drafts_total",),
    "success": ("vllm:request_success_total",),
    "generated_tokens": ("vllm:request_generation_tokens_sum",
                         "vllm:generation_tokens_total"),
}
GAUGES = {
    "running": ("vllm:num_requests_running",),
    "waiting": ("vllm:num_requests_waiting",),
    "kv_cache_usage": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
}
_SAMPLE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?Inf|NaN)"
    r"(?:\s+\d+(?:\.\d+)?)?(?:\s+#.*)?$")
_LABEL = re.compile(r'\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"((?:\\.|[^"\\])*)"\s*(?:,|$)')


def _labels(raw):
    result, pos = {}, 0
    while pos < len(raw):
        match = _LABEL.match(raw, pos)
        if not match:
            raise ValueError("invalid Prometheus label set")
        key, escaped = match.groups()
        if key in result:
            raise ValueError("duplicate Prometheus label")
        # Prometheus supports \\, \n and \"; JSON handles these escapes too.
        result[key] = json.loads('"' + escaped + '"')
        pos = match.end()
    return result


def parse_metrics(text, model):
    """Parse relevant exact metric names, selecting model-labelled series.

    Unlabelled metrics are permitted but explicitly recorded as server-wide.
    A metric mixing model-labelled and unlabelled series is ambiguous and is
    left unavailable. Multiple engines are summed; KV usage is an unweighted
    engine mean, with individual values retained in ``series``.
    """
    names = {n for group in (COUNTERS, GAUGES) for aliases in group.values() for n in aliases}
    by_name, errors = {}, []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = re.split(r"[\s{]", line, maxsplit=1)[0]
        if name not in names:
            continue
        match = _SAMPLE.fullmatch(line)
        if not match:
            errors.append("invalid sample: " + name)
            continue
        try:
            labels = _labels(match.group(2) or "")
            value = float(match.group(3))
            if not math.isfinite(value) or value < 0:
                raise ValueError("non-finite or negative value")
        except (ValueError, json.JSONDecodeError) as exc:
            errors.append(name + ": " + str(exc))
            continue
        model_label = labels.get("model_name", labels.get("model"))
        if model_label is not None and model_label != model:
            continue
        by_name.setdefault(name, []).append({"labels": labels, "value": value,
                                            "scope": "model" if model_label is not None else "server"})
    result = {"available": True, "counters": {}, "gauges": {}, "series": {},
              "scope": {"requested_model": model, "metrics": {}},
              "errors": errors, "error": None, "raw_text": text,
              "sampled_at": time.time(), "sampled_monotonic": time.monotonic()}
    for section, definitions in (("counters", COUNTERS), ("gauges", GAUGES)):
        for key, aliases in definitions.items():
            name = next((n for n in aliases if by_name.get(n)), None)
            samples = by_name.get(name, [])
            result[section][key] = None
            if not samples:
                continue
            identity = [json.dumps(s["labels"], sort_keys=True) for s in samples]
            scopes = {s["scope"] for s in samples}
            if len(set(identity)) != len(identity) or len(scopes) > 1:
                errors.append("ambiguous or duplicate series: " + name)
                continue
            samples = sorted(samples, key=lambda s: json.dumps(s["labels"], sort_keys=True))
            result["series"][key] = {"name": name, "samples": samples,
                                      "aggregation": "engine_mean" if key == "kv_cache_usage" else "sum"}
            result["scope"]["metrics"][key] = {
                "name": name, "scope": next(iter(scopes)),
                "labels": [s["labels"] for s in samples],
            }
            values = [s["value"] for s in samples]
            result[section][key] = statistics.mean(values) if key == "kv_cache_usage" else sum(values)
    result["error"] = "; ".join(errors) or None
    result["available"] = not errors
    return result


def scrape_metrics(base_url, model, timeout_s=5):
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/metrics",
                                     headers={"Accept": "text/plain"})
        with urllib.request.urlopen(req, timeout=timeout_s) as response:
            raw = response.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError("metrics response exceeds 16 MiB")
        return parse_metrics(raw.decode("utf-8"), model)
    except Exception as exc:
        return {"available": False, "counters": {k: None for k in COUNTERS},
                "gauges": {k: None for k in GAUGES}, "series": {},
                "scope": {"requested_model": model, "metrics": {}},
                "errors": [type(exc).__name__ + ": " + str(exc)],
                "error": type(exc).__name__ + ": " + str(exc), "raw_text": None,
                "sampled_at": time.time(), "sampled_monotonic": time.monotonic()}


def metrics_delta(before, after):
    result = {"available": False, "counters": {k: None for k in COUNTERS},
              "errors": [], "scope": after.get("scope") if after else None,
              "elapsed_s": None}
    if not before or not after or not before.get("available") or not after.get("available"):
        result["errors"].append("metrics sample unavailable")
        return result
    result["elapsed_s"] = after["sampled_monotonic"] - before["sampled_monotonic"]
    if before.get("scope") != after.get("scope"):
        result["errors"].append("metric scope/series changed between samples")
        return result
    for key in COUNTERS:
        first, last = before["counters"].get(key), after["counters"].get(key)
        if first is None or last is None:
            result["errors"].append("counter unavailable: " + key)
        elif last < first:
            result["errors"].append("counter reset: " + key)
        else:
            result["counters"][key] = last - first
    result["available"] = not result["errors"]
    return result


def wait_idle(base_url, model, quiet_s, timeout_s, poll_s=1,
              fetcher=None, sleeper=None, clock=None):
    """Require continuous idle observations; never reset/clear the service.

    Missing activity counters make isolation unprovable and are rejected.
    A monotonic counter change (including reset) or a label-set change restarts
    the quiet interval. Caller must abort subsequent rounds on failure.
    """
    if quiet_s < 0 or timeout_s <= 0 or poll_s <= 0 or timeout_s < quiet_s:
        raise ValueError("invalid idle wait interval")
    fetch = fetcher or (lambda: scrape_metrics(base_url, model))
    sleep, now = sleeper or time.sleep, clock or time.monotonic
    start, quiet_start, previous = now(), None, None
    samples = []
    while True:
        if now() - start > timeout_s:
            raise TimeoutError("service did not remain idle before deadline")
        sample = fetch()
        t = now()
        if t - start > timeout_s:
            raise TimeoutError("service idle observation exceeded deadline")
        if not sample.get("available"):
            raise RuntimeError("cannot verify service idle: metrics unavailable")
        gauges = sample.get("gauges", {})
        counters = sample.get("counters", {})
        if any(gauges.get(k) is None for k in ("running", "waiting")):
            raise RuntimeError("cannot verify service idle: running/waiting gauges unavailable")
        if counters.get("success") is None or counters.get("generated_tokens") is None:
            raise RuntimeError("cannot verify service idle: request/token activity counters unavailable")
        state = {"success": counters["success"], "generated_tokens": counters["generated_tokens"],
                 "scope": sample.get("scope")}
        idle = gauges["running"] == 0 and gauges["waiting"] == 0
        changed = previous is not None and state != previous
        if not idle:
            quiet_start = None
        elif quiet_start is None or changed:
            quiet_start = t
        samples.append({"elapsed_s": t - start, "running": gauges["running"],
                        "waiting": gauges["waiting"], "success": counters["success"],
                        "generated_tokens": counters["generated_tokens"], "activity_changed": changed})
        previous = state
        if idle and quiet_start is not None and t - quiet_start >= quiet_s:
            return {"idle": True, "elapsed_s": t - start, "quiet_s": t - quiet_start,
                    "samples": samples, "last_metrics": sample,
                    "limitation": "polling proves sampled quietness, not exclusive ownership"}
        remaining = timeout_s - (now() - start)
        if remaining <= 0:
            raise TimeoutError("service did not remain idle before deadline")
        sleep(min(poll_s, remaining))


class GpuSampler:
    """Sample selected GPUs only. start() is explicit; import does nothing."""
    FIELDS = ("index,uuid,power.draw,temperature.gpu,clocks.sm,memory.used,"
              "utilization.gpu,utilization.memory,clocks_throttle_reasons.active")

    def __init__(self, ids, interval_s=1):
        if not ids or interval_s <= 0:
            raise ValueError("GPU ids and positive sample interval are required")
        self.ids = [str(i) for i in ids]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("duplicate GPU ids")
        self.interval_s = interval_s
        self.samples, self.errors = [], []
        self._stop = threading.Event()
        self._thread = None

    @staticmethod
    def _number(value):
        try:
            parsed = float(value)
            return parsed if math.isfinite(parsed) else None
        except (TypeError, ValueError):
            return None

    def _query(self):
        command = ["nvidia-smi", "--query-gpu=" + self.FIELDS,
                   "--format=csv,noheader,nounits", "-i", ",".join(self.ids)]
        proc = subprocess.run(command, capture_output=True, text=True, timeout=5)
        if proc.returncode:
            raise RuntimeError("nvidia-smi failed: " + proc.stderr.strip()[:300])
        rows = []
        for line in proc.stdout.splitlines():
            fields = [v.strip() for v in line.split(",")]
            if len(fields) != 9:
                raise ValueError("unexpected nvidia-smi column count")
            try:
                mask = int(fields[8], 16) if fields[8].lower().startswith("0x") else int(fields[8])
            except ValueError:
                mask = None
            rows.append({"index": fields[0], "uuid": fields[1],
                         **{key: self._number(fields[n]) for n, key in enumerate(
                             ("power_w", "temperature_c", "sm_clock_mhz", "memory_used_mib",
                              "gpu_activity_pct", "memory_activity_pct"), 2)},
                         "throttle_mask": mask,
                         "throttle_active": bool(mask) if mask is not None else None})
        if len(rows) != len(self.ids):
            raise ValueError("nvidia-smi did not return every requested GPU")
        # Numeric selections must match actual indices. UUID selections are
        # permitted and verified against the returned UUIDs.
        actual = {r["index"] for r in rows} | {r["uuid"] for r in rows}
        if not all(gpu in actual for gpu in self.ids):
            raise ValueError("nvidia-smi returned unexpected GPU identities")
        return rows

    def _loop(self):
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                rows = self._query()
                powers = [r["power_w"] for r in rows]
                self.samples.append({"sampled_at": time.time(), "sampled_monotonic": started,
                                     "gpus": rows,
                                     "total_power_w": sum(powers) if all(p is not None for p in powers) else None})
            except Exception as exc:
                self.errors.append({"sampled_at": time.time(), "error": type(exc).__name__ + ": " + str(exc)})
            self._stop.wait(max(0, self.interval_s - (time.monotonic() - started)))

    def start(self):
        if self._thread is not None:
            raise RuntimeError("GPU sampler can only be started once")
        self._thread = threading.Thread(target=self._loop, name="matrix-gpu-observer", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()  # each subprocess has a finite 5-second timeout
        per_gpu = {}
        keys = ("power_w", "temperature_c", "sm_clock_mhz", "memory_used_mib",
                "gpu_activity_pct", "memory_activity_pct")
        for sample in self.samples:
            for row in sample["gpus"]:
                per_gpu.setdefault(row["uuid"], []).append(row)
        summaries = {}
        for gpu, rows in per_gpu.items():
            stats = {}
            for key in keys:
                vals = [r[key] for r in rows if r[key] is not None]
                stats[key] = {"mean": statistics.mean(vals) if vals else None,
                              "min": min(vals) if vals else None,
                              "max": max(vals) if vals else None,
                              "samples": len(vals)}
            masks = [r["throttle_active"] for r in rows if r["throttle_active"] is not None]
            stats["throttle_active_samples"] = sum(masks) if masks else None
            stats["throttle_observed_samples"] = len(masks)
            stats["index"] = rows[0]["index"]
            summaries[gpu] = stats
        total = [s["total_power_w"] for s in self.samples if s["total_power_w"] is not None]
        return {"available": bool(self.samples), "complete": bool(self.samples) and not self.errors,
                "gpu_ids": self.ids, "samples": self.samples, "errors": self.errors,
                "per_gpu": summaries,
                "total_power_w": {"mean": statistics.mean(total) if total else None,
                                  "max": max(total) if total else None},
                "notes": ["activity percentages are active-time ratios, not hardware throughput utilization",
                          "nonzero throttle masks are sampled states, not counts of distinct throttling events"]}
