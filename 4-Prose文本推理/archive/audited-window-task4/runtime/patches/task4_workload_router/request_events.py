"""Opt-in request diagnostics: hashes and scalar measurements, never payloads."""
import json
import os
import threading
import time
from pathlib import Path
from .telemetry import ROOT, configured_directory, request_key

FIELDS = frozenset({
    "rank", "prompt_tokens", "predicted_local_prefix_tokens", "route_source",
    "actual_local_cached_tokens", "actual_external_cached_tokens", "ttft_ms",
    "elapsed_ms", "had_first_token", "abort_requested", "pending",
})
EVENTS = frozenset({"route", "prefill", "first_token", "finish", "abort_requested"})


class RequestEventWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.write_errors = 0

    def emit(self, event, request_id, **fields):
        if event not in EVENTS or fields.keys() - FIELDS:
            raise ValueError("Unsupported request telemetry fields")
        row = {"event": event, "request": request_key(request_id),
               "monotonic_ns": time.monotonic_ns(), **fields}
        payload = (json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n").encode()
        try:
            with self.lock:
                fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                try:
                    if os.write(fd, payload) != len(payload):
                        self.write_errors += 1
                finally:
                    os.close(fd)
        except OSError:
            self.write_errors += 1


def configured_writer():
    if os.environ.get("TASK4_WORKLOAD_REQUEST_EVENTS") != "1":
        return None
    value = os.environ.get("TASK4_WORKLOAD_REQUEST_EVENTS_PATH", "")
    if value:
        path = Path(value).resolve()
    else:
        directory = configured_directory()
        if directory is None:
            raise ValueError("Request telemetry requires a generation output directory")
        path = directory / "request-events.jsonl"
    if not path.is_relative_to(ROOT):
        raise ValueError("Request event output must be under task4")
    path.parent.mkdir(parents=True, exist_ok=True)
    return RequestEventWriter(path)
