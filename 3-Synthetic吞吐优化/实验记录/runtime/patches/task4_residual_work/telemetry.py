"""CPU-only, bounded-frequency, per-rank snapshots; no rank rendezvous."""
import hashlib
import json
import math
import os
import time
from pathlib import Path

ROOT = Path("/home/zoujiarui/aiinfra/task4").resolve()

def request_key(request_id):
    return hashlib.blake2b(request_id.encode(), digest_size=16).hexdigest()

def configured_directory():
    value = os.environ.get("TASK4_WORKLOAD_SNAPSHOT_DIR", "")
    if not value:
        return None
    directory = Path(value).resolve()
    if not directory.is_relative_to(ROOT):
        raise ValueError("Snapshot directory must be under task4")
    return directory

def remaining_prefill(request):
    # Stale work belongs to a preempted generation. It must not be subtracted
    # from the new generation's optimistic computed counter.
    stale = int(getattr(request, "num_stale_output_tokens", 0))
    current_inflight = max(0, int(getattr(request, "num_in_flight_tokens", 0))-stale)
    processed = max(0, int(request.num_computed_tokens)-current_inflight)
    return max(0, int(request.num_prompt_tokens)-processed)

def admission_pending(request):
    """True only before first cache lookup/scheduling, never after preemption."""
    status = getattr(getattr(request, "status", None), "name", None)
    stats = getattr(request, "prefill_stats", None)
    return (status in ("WAITING", "WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR")
            and int(getattr(request, "num_preemptions", 0)) == 0
            and int(request.num_computed_tokens) == 0
            and int(getattr(request, "num_in_flight_tokens", 0)) == 0
            and int(getattr(request, "num_stale_output_tokens", 0)) == 0
            and stats is not None
            and int(getattr(stats, "num_prompt_tokens", 0)) == 0)

def configured_generation():
    generation = os.environ.get("TASK4_WORKLOAD_GENERATION", "")
    if not generation:
        raise ValueError("Set a fresh TASK4_WORKLOAD_GENERATION for each launch")
    return generation

class SnapshotWriter:
    def __init__(self, directory, rank, interval=.05, generation=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.rank, self.interval, self.last = rank, interval, -float("inf")
        self.generation = generation or configured_generation()
        self.sequence = 0

    def publish(self, scheduler, force=False, now=None):
        now = time.monotonic() if now is None else now
        if not force and now - self.last < self.interval:
            return
        rows = {}
        inflight = {}
        for work in getattr(scheduler, "_task4_inflight_prefill", {}).values():
            for rid, amount in work.items():
                inflight[rid] = inflight.get(rid, 0) + amount
        for req_id, request in scheduler.requests.items():
            if request.is_finished():
                continue
            remaining = remaining_prefill(request)
            stale = min(inflight.get(req_id, 0), int(getattr(request, "num_stale_output_tokens", 0)))
            remaining += stale
            rows[request_key(req_id)] = {
                "remaining": remaining,
                "phase": "prefill" if remaining else "decode",
                "prompt": int(request.num_prompt_tokens),
                "admission_pending": admission_pending(request),
            }
        for req_id, request in scheduler.requests.items():
            key = request_key(req_id)
            stats = getattr(request, "prefill_stats", None)
            if key in rows and stats is not None and int(stats.num_prompt_tokens) > 0:
                rows[key]["admitted_local_cached_tokens"] = max(0,int(stats.num_local_cached_tokens))
                rows[key]["admitted_external_cached_tokens"] = max(0,int(stats.num_external_cached_tokens))
                rows[key]["num_preemptions"] = int(getattr(request,"num_preemptions",0))
        # Already-aborted requests may still have a GPU batch in flight.
        orphans = {request_key(rid): amount for rid, amount in inflight.items()
                   if request_key(rid) not in rows}
        orphan = sum(orphans.values())
        self.sequence += 1
        payload = {
            "schema": 2, "generation": self.generation, "rank": self.rank, "pid": os.getpid(),
            "time": now, "sequence": self.sequence, "requests": rows,
            "orphan_prefill": orphan, "orphan_requests": orphans,
            "kv": float(scheduler.kv_cache_manager.usage),
            "token_budget": int(scheduler.max_num_scheduled_tokens),
            "max_seqs": int(scheduler.max_num_active_reqs),
        }
        target = self.directory / f"rank-{self.rank}.json"
        temporary = target.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(payload, separators=(",", ":")))
        os.replace(temporary, target)
        self.last = now

class SnapshotReader:
    def __init__(self, directory, max_age=2., interval=.05, generation=None):
        self.directory = Path(directory)
        self.max_age, self.interval = max_age, interval
        self.generation = generation or configured_generation()
        self.last, self.cached = -float("inf"), None

    def read(self, ranks, now=None):
        now = time.monotonic() if now is None else now
        if now - self.last < self.interval:
            # Cached objects must still be fresh when reused.
            data = self.cached
        else:
            data = []
            try:
                for rank in range(ranks):
                    row = json.loads((self.directory / f"rank-{rank}.json").read_text())
                    if row["schema"] != 2 or row["rank"] != rank or row["generation"] != self.generation:
                        raise ValueError("Snapshot schema/rank mismatch")
                    if not all(math.isfinite(row[k]) and row[k]>=0 for k in ("kv","token_budget","max_seqs","orphan_prefill","time")):
                        raise ValueError("Invalid work totals")
                    if not isinstance(row["pid"], int) or row["pid"]<=0:
                        raise ValueError("Invalid publisher PID")
                    if not isinstance(row["requests"], dict) or not isinstance(row["orphan_requests"], dict):
                        raise ValueError("Invalid request map")
                    if any(not isinstance(amount, int) or amount < 0
                           for amount in row["orphan_requests"].values()):
                        raise ValueError("Invalid orphan work")
                    if set(row["requests"]) & set(row["orphan_requests"]):
                        raise ValueError("Request appears in both active and orphan work")
                    if sum(row["orphan_requests"].values()) != row["orphan_prefill"]:
                        raise ValueError("Orphan work total mismatch")
                    for request in row["requests"].values():
                        for field in ("admitted_local_cached_tokens","admitted_external_cached_tokens","num_preemptions"):
                            if field in request and (not isinstance(request[field],int) or isinstance(request[field],bool) or request[field] < 0):
                                raise ValueError("Invalid admission feedback")
                        if "admission_pending" in request and not isinstance(request["admission_pending"], bool):
                            raise ValueError("Invalid admission state")
                        if request["phase"] not in ("prefill", "decode") or not math.isfinite(request["remaining"]) or request["remaining"] < 0:
                            raise ValueError("Invalid work entry")
                    data.append(row)
            except (OSError, ValueError, TypeError, KeyError):
                data = None
            self.last, self.cached = now, data
        if data is None or len(data) != ranks:
            return None
        for row in data:
            age = now-row["time"]
            if not math.isfinite(row["time"]) or age < 0:
                return None
            if age > self.max_age:
                # Idle engines do not schedule heartbeats. Empty snapshots are
                # usable in single-frontend mode while their exact PID lives;
                # newly dispatched requests remain in the frontend ledger.
                if row["requests"] or row["orphan_prefill"]:
                    return None
                try:
                    os.kill(row["pid"], 0)
                except (ProcessLookupError, PermissionError, TypeError, ValueError):
                    return None
        return data
