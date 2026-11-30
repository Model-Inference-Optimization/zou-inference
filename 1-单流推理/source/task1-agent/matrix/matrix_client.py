"""Bounded streaming client and measurements for matrix_run.

Importing this module performs no I/O.  Only run_round/stream_request send
requests.  Token counts come from server usage; missing usage is not estimated.
"""
from __future__ import annotations

import codecs
import concurrent.futures as futures
import http.client
import json
import math
import random
import socket
import statistics
import threading
import time
from urllib.parse import urlsplit


_deadline_condition = threading.Condition()
_deadlines = {}
_deadline_thread = None


def _deadline_loop():
    global _deadline_thread
    while True:
        with _deadline_condition:
            if not _deadlines:
                _deadline_thread = None
                return
            now = time.monotonic()
            due = [key for key, (deadline, _) in _deadlines.items() if deadline <= now]
            if not due:
                earliest = min(deadline for deadline, _ in _deadlines.values())
                _deadline_condition.wait(max(0.0, earliest - now))
                continue
            callbacks = [_deadlines.pop(key)[1] for key in due]
        for callback in callbacks:
            callback()


def _watch_deadline(deadline, callback):
    """One deadline thread for all requests, rather than one Timer per stream."""
    global _deadline_thread
    key = object()
    with _deadline_condition:
        _deadlines[key] = (deadline, callback)
        if _deadline_thread is None:
            _deadline_thread = threading.Thread(target=_deadline_loop, daemon=True,
                                                name="matrix-request-deadlines")
            _deadline_thread.start()
        _deadline_condition.notify()
    return key


def _cancel_deadline(key):
    with _deadline_condition:
        _deadlines.pop(key, None)
        _deadline_condition.notify()


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _reject_json_constant(value):
    raise ValueError("non-finite JSON number: " + value)


def _finite_json_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("non-finite JSON number: " + value)
    return parsed


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("total request deadline exceeded")
    return remaining


def _connection(base_url, timeout_s):
    parsed = urlsplit(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("base_url must be an http(s) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("base_url must not contain credentials, query or fragment")
    cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = cls(parsed.hostname, parsed.port, timeout=timeout_s)
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        pass
    elif path.endswith("/v1"):
        path += "/chat/completions"
    else:
        path += "/v1/chat/completions"
    return conn, path


def _set_timeout(conn, response, remaining):
    """Use the remaining *total* deadline for each blocking socket read."""
    sock = getattr(conn, "sock", None)
    if sock is None and response is not None:
        # HTTPConnection releases its socket for Connection: close responses.
        raw = getattr(getattr(response, "fp", None), "raw", None)
        sock = getattr(raw, "_sock", None)
    if sock is not None:
        sock.settimeout(remaining)
    conn.timeout = remaining


def _new_request(request_id, scheduled_at):
    now = time.monotonic()
    return {
        "request_id": request_id, "wall_start": time.time(),
        "scheduled_at": scheduled_at, "t0": now, "t_first": None,
        "t_first_content": None, "t_last": None, "t_end": None,
        "client_lag_s": max(0.0, now - scheduled_at) if scheduled_at is not None else 0.0,
        "status_code": None, "http_ok": False, "stream_complete": False,
        "finish_reason": None, "error": None, "request_ok": False,
        "measurement_valid": False, "success": False,
        "completion_tokens": None, "prompt_tokens": None,
        "first_chunk_tokens": None, "first_chunk_tokens_exact": False,
        "n_chunks": 0, "chunk_intervals_ms": [], "events": [],
        "text": "", "reasoning": "", "tool_calls": [], "usage": None,
        "ttft_ms": None, "ttfo_ms": None, "e2e_ms": None,
        "decode_conventional_tps": None, "decode_exact_tps": None,
        "tpot_conventional_ms": None, "tpot_exact_ms": None,
        "decode_full_response_conventional_tps": None,
        "decode_duration_s": None, "tail_duration_s": None,
    }


def _text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(x.get("text", "") for x in value
                       if isinstance(x, dict) and isinstance(x.get("text"), str))
    return ""


def _event(result, data, at):
    """Consume one JSON SSE event, including events with both usage and text."""
    result["events"].append({"at": at, "elapsed_s": at - result["t0"], "data": data})
    if data.get("error"):
        raise RuntimeError("server stream error: " + json.dumps(data["error"], ensure_ascii=False))
    usage = data.get("usage")
    if isinstance(usage, dict):
        result["usage"] = usage
    choices = data.get("choices") or []
    if not choices:
        return
    if len(choices) != 1 or choices[0].get("index", 0) != 0:
        raise ValueError("matrix client requires exactly one generated choice (n=1)")
    choice = choices[0]
    delta = choice.get("delta") or {}
    if choice.get("finish_reason") is not None:
        result["finish_reason"] = choice["finish_reason"]
    content = _text(delta.get("content"))
    reasoning = _text(delta.get("reasoning_content")) or _text(delta.get("reasoning"))
    tool_calls = delta.get("tool_calls") or []
    if not (content or reasoning or tool_calls):
        return
    if result["t_first"] is None:
        result["t_first"] = at
    else:
        result["chunk_intervals_ms"].append((at - result["t_last"]) * 1000.0)
    if content and result["t_first_content"] is None:
        result["t_first_content"] = at
    result["t_last"] = at
    result["n_chunks"] += 1
    result["text"] += content
    result["reasoning"] += reasoning
    result["tool_calls"].extend(tool_calls)
    result.setdefault("_output_usage", []).append(
        usage.get("completion_tokens") if isinstance(usage, dict) else None)


def _finalize(result):
    result["t_end"] = time.monotonic()
    result["e2e_ms"] = (result["t_end"] - result["t0"]) * 1000.0
    if result["t_first"] is not None:
        result["ttft_ms"] = (result["t_first"] - result["t0"]) * 1000.0
    if result["t_first_content"] is not None:
        result["ttfo_ms"] = (result["t_first_content"] - result["t0"]) * 1000.0
    usage = result["usage"] or {}
    for name in ("completion_tokens", "prompt_tokens"):
        if _count(usage.get(name)):
            result[name] = usage[name]
    counts = result.pop("_output_usage", [])
    tokens = result["completion_tokens"]
    complete_counts = (bool(counts) and all(_count(n) for n in counts)
                       and counts[0] > 0
                       and all(a < b for a, b in zip(counts, counts[1:]))
                       and counts[-1] == tokens)
    if complete_counts:
        result["first_chunk_tokens"] = counts[0]
        result["first_chunk_tokens_exact"] = True
    result["request_ok"] = bool(result["http_ok"] and result["stream_complete"]
                                and result["finish_reason"] and not result["error"])
    result["measurement_valid"] = bool(
        _count(tokens) and tokens > 0 and _count(result["prompt_tokens"])
        and result["t_first"] is not None and result["t_last"] is not None)
    result["success"] = result["request_ok"] and result["measurement_valid"]
    if result["t_last"] is not None:
        result["tail_duration_s"] = result["t_end"] - result["t_last"]
    if result["measurement_valid"]:
        span = result["t_last"] - result["t_first"]
        full_span = result["t_end"] - result["t_first"]
        result["decode_duration_s"] = span
        if tokens > 1 and span > 0:
            result["decode_conventional_tps"] = (tokens - 1) / span
            result["tpot_conventional_ms"] = 1000.0 * span / (tokens - 1)
        if tokens > 1 and full_span > 0:
            result["decode_full_response_conventional_tps"] = (tokens - 1) / full_span
        if complete_counts and tokens > counts[0] and span > 0:
            result["decode_exact_tps"] = (tokens - counts[0]) / span
            result["tpot_exact_ms"] = 1000.0 * span / (tokens - counts[0])
    return result


def stream_request(base_url, payload, timeout_s, request_id="", scheduled_at=None):
    """Send one finite streaming request; return text, usage and event timings.

    ``decode_conventional_tps`` uses (N-1)/(last output-first output) and is
    explicitly an approximation for speculative multi-token chunks.  The exact
    variant is emitted only when every output event carries monotonic cumulative
    server usage and the last output count equals the final completion count.
    """
    if not _number(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be positive and finite")
    # Validate before assigning a payload to raw output or opening a connection.
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    result = _new_request(request_id, scheduled_at)
    result["request_payload"] = payload
    conn = response = watchdog = None
    expired = threading.Event()
    deadline = result["t0"] + timeout_s

    def expire():
        # Abort a drip-fed HTTP header/body as well as a fully stalled read.
        expired.set()
        sock = getattr(conn, "sock", None)
        if sock is None and response is not None:
            sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
    try:
        if payload.get("n", 1) != 1 or not payload.get("stream"):
            raise ValueError("matrix client requires stream=true and n=1")
        conn, path = _connection(base_url, _remaining(deadline))
        watchdog = _watch_deadline(deadline, expire)
        conn.request("POST", path, body, {"Content-Type": "application/json",
                                         "Accept": "text/event-stream"})
        _set_timeout(conn, None, _remaining(deadline))
        response = conn.getresponse()
        result["status_code"] = response.status
        result["http_ok"] = 200 <= response.status < 300
        if not result["http_ok"]:
            raise RuntimeError("HTTP %s %s" % (response.status, response.reason))
        decoder = codecs.getincrementaldecoder("utf-8")("strict")
        pending = ""
        data_lines = []
        done = False

        def consume_line(line):
            nonlocal done, data_lines
            if line == "":
                if not data_lines:
                    return
                data = "\n".join(data_lines)
                data_lines = []
                if data.strip() == "[DONE]":
                    done = True
                    result["stream_complete"] = True
                    return
                obj = json.loads(data, parse_constant=_reject_json_constant,
                                 parse_float=_finite_json_float)
                if not isinstance(obj, dict):
                    raise ValueError("SSE JSON event is not an object")
                _event(result, obj, time.monotonic())
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))

        while not done:
            _set_timeout(conn, response, _remaining(deadline))
            block = response.read1(65536)
            if not block:
                pending += decoder.decode(b"", final=True)
                if pending:
                    consume_line(pending.rstrip("\r"))
                consume_line("")
                break
            pending += decoder.decode(block)
            while "\n" in pending and not done:
                line, pending = pending.split("\n", 1)
                consume_line(line.rstrip("\r"))
        if not result["stream_complete"]:
            raise ValueError("stream ended without [DONE]")
        if expired.is_set():
            raise TimeoutError("total request deadline exceeded")
    except Exception as exc:
        if expired.is_set():
            exc = TimeoutError("total request deadline exceeded")
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if watchdog is not None:
            _cancel_deadline(watchdog)
        if response is not None:
            response.close()
        if conn is not None:
            conn.close()
    return _finalize(result)


def run_round(base_url, payload_factory, concurrency, arrival, duration_s,
              max_requests, timeout_s, seed=0, sender=None, *,
              min_duration_s=None, min_successful_requests=None,
              check_interval_s=10.0, target_requests=None):
    """Run a bounded admission interval, then drain all admitted requests.

    Open-loop offers at a full concurrency cap are recorded as client drops;
    they are never accumulated in an unbounded queue.  max_requests bounds
    *offered* requests, including these drops.  A budget-shortened interval is
    explicitly marked and must not be treated as a full steady-state sample.

    duration_s is always the hard admission limit.  Optional minimum duration
    and valid successful completion count are checked together at fixed time
    checkpoints; they establish sampling minima, not statistical stability.
    Alternatively, closed-loop target_requests bounds the exact number sent
    for a fixed-request benchmark.  This normal stop is not budget exhaustion.
    All admitted requests are drained after admission stops; each retains its
    own timeout_s total request deadline.  Drain time is included in wall time.
    """
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if isinstance(max_requests, bool) or not isinstance(max_requests, int) or max_requests < 1:
        raise ValueError("max_requests must be a positive integer")
    if not _number(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be positive and finite")
    if not _number(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be positive and finite")
    mode = arrival.get("mode")
    if mode not in ("closed-loop", "fixed", "poisson"):
        raise ValueError("unknown arrival mode")
    rate = arrival.get("rate")
    if mode != "closed-loop" and (not _number(rate) or rate <= 0):
        raise ValueError("open-loop arrival requires a positive finite rate")
    if mode == "closed-loop" and rate is not None:
        raise ValueError("closed-loop arrival must not have a rate")
    if not _number(check_interval_s) or check_interval_s <= 0:
        raise ValueError("check_interval_s must be positive and finite")
    adaptive = min_duration_s is not None or min_successful_requests is not None
    if adaptive:
        if (not _number(min_duration_s) or min_duration_s < 0
                or min_duration_s > duration_s):
            raise ValueError("adaptive sampling requires 0 <= min_duration_s <= duration_s")
        if not _count(min_successful_requests) or min_successful_requests < 1:
            raise ValueError("adaptive sampling requires positive integer min_successful_requests")
    if target_requests is not None:
        if not _count(target_requests) or not 1 <= target_requests <= max_requests:
            raise ValueError("target_requests must be a positive integer <= max_requests")
        if mode != "closed-loop" or adaptive:
            raise ValueError("target_requests requires closed-loop without adaptive sampling")
    sender = sender or stream_request
    start = time.monotonic()
    deadline = start + duration_s
    rng = random.Random(seed)
    result = {
        "started_monotonic": start, "ended_monotonic": None,
        "arrival": dict(arrival), "concurrency": concurrency,
        "max_requests": max_requests, "duration_s": duration_s,
        "offered": 0, "admitted": 0, "completed": 0, "client_dropped": 0,
        "max_inflight": 0, "admission_duration_s": 0.0,
        "wall_duration_s": 0.0, "drain_duration_s": 0.0,
        "request_budget_exhausted": False, "requests": [],
        "admission_events": [], "inflight_events": [],
        "termination_reason": None, "stopping_checks": [],
        "stopping_policy": {
            "mode": "fixed_requests" if target_requests is not None else
                    "adaptive_minima" if adaptive else "fixed_duration",
            "max_admission_duration_s": duration_s,
            "min_duration_s": min_duration_s,
            "min_successful_requests": min_successful_requests,
            "check_interval_s": check_interval_s if adaptive else None,
            "target_requests": target_requests,
            "request_timeout_s": timeout_s,
            "stability": "not_established_by_stopping_rule",
        },
    }
    lock = threading.Lock()
    inflight = 0

    def invoke(index, scheduled):
        nonlocal inflight
        with lock:
            inflight += 1
            result["max_inflight"] = max(result["max_inflight"], inflight)
            result["inflight_events"].append({"at": time.monotonic(), "inflight": inflight})
        try:
            return sender(base_url, payload_factory(index), timeout_s,
                          request_id="request-%d" % index, scheduled_at=scheduled)
        except Exception as exc:
            failed = _new_request("request-%d" % index, scheduled)
            failed["error"] = {"type": type(exc).__name__, "message": str(exc)}
            return _finalize(failed)
        finally:
            with lock:
                inflight -= 1
                result["inflight_events"].append({"at": time.monotonic(), "inflight": inflight})

    submitted, collected = {}, set()
    successful_completed = 0

    def collect(done):
        nonlocal successful_completed
        for future in done:
            if future in collected:
                continue
            try:
                request = future.result()
            except BaseException as exc:
                index, scheduled = submitted[future]
                request = _new_request("request-%d" % index, scheduled)
                request["error"] = {"type": type(exc).__name__, "message": str(exc)}
                if future.cancelled():
                    request["cancelled_before_start"] = True
                request = _finalize(request)
                result["requests"].append(request)
                result["completed"] += 1
                collected.add(future)
                if not future.cancelled():
                    raise
                continue
            result["requests"].append(request)
            result["completed"] += 1
            successful_completed += bool(request.get("success") and request.get("measurement_valid"))
            collected.add(future)

    pool = futures.ThreadPoolExecutor(max_workers=min(concurrency, max_requests))
    interrupted = None
    try:
        pending = set()
        next_offer = start if mode != "poisson" else start + rng.expovariate(rate)
        next_check = start + check_interval_s if adaptive else deadline
        while True:
            finished = {f for f in pending if f.done()}
            pending -= finished
            collect(finished)
            now = time.monotonic()
            if target_requests is not None and result["admitted"] >= target_requests:
                result["termination_reason"] = "target_requests_admitted"
                break
            if now >= deadline:
                result["termination_reason"] = "max_duration_reached"
                break
            if adaptive and now >= next_check:
                # Missed checkpoints are recorded, never reconstructed using
                # completions that happened after their scheduled observation.
                check_number = math.floor((now - start) / check_interval_s)
                scheduled_elapsed = check_number * check_interval_s
                minimum_met = (scheduled_elapsed >= min_duration_s
                               and successful_completed >= min_successful_requests)
                result["stopping_checks"].append({
                    "scheduled_elapsed_s": scheduled_elapsed,
                    "observed_elapsed_s": now - start,
                    "missed_checkpoints": max(0, math.floor((now - next_check) / check_interval_s)),
                    "successful_completed": successful_completed,
                    "sampling_minima_met": minimum_met,
                })
                next_check = start + (check_number + 1) * check_interval_s
                if minimum_met:
                    result["termination_reason"] = "minimum_evidence_reached"
                    break
            if result["offered"] >= max_requests:
                result["request_budget_exhausted"] = True
                result["termination_reason"] = "max_requests_reached"
                break
            wake_at = min(deadline, next_check) if adaptive else deadline
            if mode == "closed-loop":
                if len(pending) >= concurrency:
                    done, _ = futures.wait(pending, timeout=max(0.0, wake_at - now),
                                           return_when=futures.FIRST_COMPLETED)
                    pending -= done
                    collect(done)
                    continue
                scheduled = now
            else:
                if next_offer >= wake_at:
                    time.sleep(max(0.0, wake_at - now))
                    continue
                if now < next_offer:
                    time.sleep(min(next_offer, wake_at) - now)
                    continue
                scheduled = next_offer
                next_offer += (1.0 / rate if mode == "fixed" else rng.expovariate(rate))
            index = result["offered"]
            result["offered"] += 1
            admission = {"index": index, "scheduled_at": scheduled, "at": time.monotonic()}
            if len(pending) >= concurrency:
                result["client_dropped"] += 1
                admission["decision"] = "client_concurrency_limit"
            else:
                try:
                    future = pool.submit(invoke, index, scheduled)
                except BaseException:
                    admission["decision"] = "client_submission_failed"
                    result["client_dropped"] += 1
                    result["admission_events"].append(admission)
                    raise
                result["admitted"] += 1
                admission["decision"] = "admitted"
                submitted[future] = (index, scheduled)
                pending.add(future)
            result["admission_events"].append(admission)
    except BaseException as exc:
        interrupted = exc
    finally:
        admission_end = time.monotonic()
        result["admission_duration_s"] = admission_end - start
        result["successful_completed_at_admission_end"] = successful_completed
        # No next point may start until every admitted worker has returned.
        # Preserve an interrupt while draining; another Ctrl-C must not leave
        # client workers quietly sending into the following measurement.
        while True:
            try:
                pool.shutdown(wait=True, cancel_futures=interrupted is not None)
                break
            except KeyboardInterrupt as exc:
                if interrupted is None:
                    interrupted = exc
        # A Ctrl-C can interrupt Python's thread.join bookkeeping. Verify the
        # actual Future states as well; do not trust a reported joined thread
        # while its network request is still executing.
        while True:
            unfinished = [future for future in submitted if not future.done()]
            if not unfinished:
                break
            try:
                futures.wait(unfinished)
            except KeyboardInterrupt as exc:
                if interrupted is None:
                    interrupted = exc
        for future in submitted:
            try:
                collect([future])
            except BaseException as exc:
                if interrupted is None:
                    interrupted = exc
    end = time.monotonic()
    result["ended_monotonic"] = end
    result["wall_duration_s"] = end - start
    result["drain_duration_s"] = end - admission_end
    result["sampling_evidence"] = {
        "successful_completed_after_drain": successful_completed,
        "minimum_duration_met": result["admission_duration_s"] >= min_duration_s if adaptive else None,
        "minimum_successful_requests_met": successful_completed >= min_successful_requests if adaptive else None,
        "target_requests_admitted": result["admitted"] == target_requests if target_requests is not None else None,
        "target_requests_successful": successful_completed == target_requests if target_requests is not None else None,
        "stability": "not_established_by_stopping_rule",
    }
    result["requests"].sort(key=lambda r: r["t0"])
    if interrupted is not None:
        result["termination_reason"] = "interrupted"
        result["interruption"] = {"type": type(interrupted).__name__, "message": str(interrupted)}
        interrupted.partial_result = result
        raise interrupted
    return result


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _distribution(values):
    values = [v for v in values if _number(v)]
    return {
        "count": len(values), "mean": statistics.mean(values) if values else None,
        "p50": _percentile(values, 0.50), "p95": _percentile(values, 0.95),
        "p99": _percentile(values, 0.99), "max": max(values) if values else None,
        "p99_sample_warning": len(values) < 100,
    }


def summarize_round(round_result, window_s=5.0):
    """Summarize without conflating output length variation and speed variation.

    Request-completion windows are provided for stability inspection.  They are
    labelled as such: tokens are assigned to each request's completion window,
    *not* claimed to be token-generation timestamps or bandwidth measurements.
    """
    if not _number(window_s) or window_s <= 0:
        raise ValueError("window_s must be positive and finite")
    requests = round_result["requests"]
    successful = [r for r in requests if r.get("success")]
    transport_failed = [r for r in requests if not r.get("request_ok")]
    measurement_failed = [r for r in requests if r.get("request_ok") and not r.get("measurement_valid")]
    total = len(requests)
    wall = round_result["wall_duration_s"]
    admission = round_result["admission_duration_s"]
    output = sum(r["completion_tokens"] for r in successful)
    inputs = sum(r["prompt_tokens"] for r in successful)
    chunks = sum(r.get("n_chunks", 0) for r in successful)
    timeouts = [r for r in transport_failed if "timeout" in str(r.get("error", "")).lower()
                or "deadline" in str(r.get("error", "")).lower()]
    result = {
        "offered": round_result["offered"], "admitted": round_result["admitted"],
        "completed": round_result["completed"], "successful": len(successful),
        "client_dropped": round_result["client_dropped"],
        "max_inflight": round_result["max_inflight"],
        "request_budget_exhausted": round_result["request_budget_exhausted"],
        "termination_reason": round_result.get("termination_reason"),
        "stopping_policy": round_result.get("stopping_policy"),
        "sampling_evidence": round_result.get("sampling_evidence"),
        "full_admission_interval": not round_result["request_budget_exhausted"]
                                   and admission >= round_result["duration_s"] * 0.99,
        "admission_duration_s": admission, "wall_duration_s": wall,
        "drain_duration_s": round_result["drain_duration_s"],
        "output_tokens": output, "input_tokens": inputs,
        "output_tps": output / wall if wall > 0 else None,
        "input_output_tps": (output + inputs) / wall if wall > 0 else None,
        "completed_qps": len(successful) / wall if wall > 0 else None,
        "offered_qps": round_result["offered"] / admission if admission > 0 else None,
        "admitted_qps": round_result["admitted"] / admission if admission > 0 else None,
        "success_pct": 100.0 * len(successful) / total if total else None,
        "request_failure_pct": 100.0 * len(transport_failed) / total if total else None,
        "measurement_failure_pct": 100.0 * len(measurement_failed) / total if total else None,
        "timeout_pct": 100.0 * len(timeouts) / total if total else None,
        "client_drop_pct": 100.0 * round_result["client_dropped"] / round_result["offered"]
                           if round_result["offered"] else None,
        "tokens_per_chunk": output / chunks if chunks else None,
        "chunk_count": chunks,
        "first_chunk_exact_requests": sum(bool(r.get("first_chunk_tokens_exact")) for r in successful),
        "decode_conventional_note": "(completion_tokens-1)/(last_output-first_output); approximate for multi-token chunks",
        "decode_exact_note": "(completion_tokens-first_chunk_tokens)/(last_output-first_output); complete server per-chunk usage only",
        "chunk_interval_note": "Inter-SSE-output-event intervals, not per-token ITL",
    }
    for key in ("ttft_ms", "ttfo_ms", "e2e_ms", "decode_conventional_tps", "decode_exact_tps",
                "tpot_conventional_ms", "tpot_exact_ms", "decode_full_response_conventional_tps",
                "client_lag_s", "tail_duration_s", "completion_tokens", "prompt_tokens"):
        source = requests if key == "client_lag_s" else successful
        result[key] = _distribution([r.get(key) for r in source])
    result["chunk_interval_ms"] = _distribution(
        [value for r in successful for value in r.get("chunk_intervals_ms", [])])
    result["finish_reasons"] = {}
    for r in requests:
        reason = str(r.get("finish_reason"))
        result["finish_reasons"][reason] = result["finish_reasons"].get(reason, 0) + 1
    windows = []
    start = round_result["started_monotonic"]
    count = int(admission // window_s)
    for index in range(count):
        begin, end = start + index * window_s, start + (index + 1) * window_s
        completed = [r for r in successful if begin <= r["t_end"] < end]
        windows.append({"start_s": index * window_s, "duration_s": window_s,
                        "completed_requests": len(completed),
                        "completed_output_tokens": sum(r["completion_tokens"] for r in completed),
                        "completion_output_tps": sum(r["completion_tokens"] for r in completed) / window_s})
    result["completion_windows"] = windows
    result["completion_window_note"] = "Completion-cohort accounting during admission; excludes partial last window and drain. Not per-token generation rate."
    result["steady_state_verdict"] = "unknown: requires repeat stability, server queue/activity and client-limit checks"
    return result
